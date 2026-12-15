"""Fast and math_exact dispatch helpers for IDM planners, agents, and agent managers."""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import shapely
from shapely.geometry import Polygon

from nuplan._fast.config import is_exact_math_mode
from nuplan._fast.exact_math import (
    _dd_add,
    _dd_gt,
    _dd_mul,
    _dd_two_prod,
    _dd_two_sum,
    exact_idm_solve,
    exact_polyline_index_project,
    exact_polyline_project_point,
    exact_within_radius,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp, get_fast_sim_cpp_geos
from nuplan._fast.occupancy import fast_square_buffer_linestring, fast_union_pair
from nuplan._fast.trajectory import build_lazy_rollout_trajectory
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObject
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState, IDMLeadAgentState
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

_SHAPELY_LIB = getattr(shapely, "lib", None)
_SHAPELY_LINE_LOCATE_SCALAR = (
    getattr(_SHAPELY_LIB, "line_locate_point_scalar", None) if _SHAPELY_LIB is not None else None
)
_SHAPELY_POINTS = getattr(_SHAPELY_LIB, "points", None) if _SHAPELY_LIB is not None else None
_PT_BUF_TLS = threading.local()

_CF_NEW = CarFootprint.__new__
_DCS_NEW = DynamicCarState.__new__
_EGO_NEW = EgoState.__new__
_VEC_NEW = StateVector2D.__new__
_BOX_NEW = OrientedBox.__new__
_AGENT_NEW = Agent.__new__


def is_stock_idm_policy(policy: Any) -> bool:
    """Return True when ``policy`` is an unmodified ``IDMPolicy`` instance."""
    return type(policy) is IDMPolicy and "solve_forward_euler_idm_policy" not in policy.__dict__


def step_idm_policy_fast(
    velocity: float,
    lead_progress: float,
    lead_velocity: float,
    lead_length_rear: float,
    policy: IDMPolicy,
    tspan: float,
    *,
    exact_mode: Optional[bool] = None,
) -> Tuple[float, float]:
    """Compute one IDM policy step ``(delta_progress, next_velocity)`` in ``algo_exact`` or ``math_exact``."""
    use_exact = is_exact_math_mode() if exact_mode is None else exact_mode
    if use_exact:
        return exact_idm_solve(
            0.0,
            float(velocity),
            float(lead_progress),
            float(lead_velocity),
            float(lead_length_rear),
            float(policy._target_velocity),
            float(policy._min_gap_to_lead_agent),
            float(policy._headway_time),
            float(policy._accel_max),
            float(policy._decel_max),
            float(tspan),
        )
    v = velocity
    tv = policy._target_velocity
    mg = policy._min_gap_to_lead_agent
    ht = policy._headway_time
    amax = policy._accel_max
    dmax = policy._decel_max
    s_star = mg + v * ht + (v * (v - lead_velocity)) / (2 * math.sqrt(amax * dmax))
    s_alpha = max(lead_progress - 0 - lead_length_rear, mg)
    v_dot = amax * (1 - (v / tv) ** 4 - (s_star / s_alpha) ** 2)
    return 0 + tspan * v, max(v + tspan * min(max(-dmax, v_dot), amax), 0)


def fast_idm_expanded_ego_path(
    ego_path: Any,
    ego_state: EgoState,
    ego_idm_state: IDMAgentState,
    target_velocity: float,
    planned_horizon: float,
) -> Polygon:
    """Build the ego's square-buffered expanded path unioned with ego footprint."""
    ego_footprint = ego_state.car_footprint
    lo = ego_path._start_progress
    hi = ego_path._end_progress
    p = ego_idm_state.progress
    start_p = lo if not (p > lo) else (hi if p > hi else p)
    ep_raw = p + abs(target_velocity) * planned_horizon
    end_p = lo if not (ep_raw > lo) else (hi if ep_raw > hi else ep_raw)
    pts_xy = ego_path._fast_trim_xy(start_p, end_p)
    expanded_path = fast_square_buffer_linestring(pts_xy, ego_footprint._width / 2)
    return fast_union_pair(expanded_path, ego_footprint.geometry)


def try_fast_idm_leading_object(
    planner: Any,
    base_cls: Type[Any],
    ego_idm_state: IDMAgentState,
    ego_state: EgoState,
    occupancy_map: Any,
    unique_observations: Dict[str, SceneObject],
) -> Optional[IDMLeadAgentState]:
    """Run C++20/exact corridor nearest-entry query for ``AbstractIDMPlanner._get_leading_object``."""
    ego_path = planner._ego_path
    if not (
        isinstance(occupancy_map, STRTreeOccupancyMap)
        and ego_path is not None
        and getattr(ego_path, "_fast_enabled", False)
        and type(planner)._get_expanded_ego_path is base_cls._get_expanded_ego_path
        and "_get_expanded_ego_path" not in planner.__dict__
    ):
        return None
    exact_mode = is_exact_math_mode()
    cpp_mod = get_fast_sim_cpp() if exact_mode else get_fast_sim_cpp_geos()
    if cpp_mod is None and not exact_mode:
        return None
    lo = ego_path._start_progress
    hi = ego_path._end_progress
    p = ego_idm_state.progress
    start_p = lo if not (p > lo) else (hi if p > hi else p)
    ep_raw = p + abs(planner._policy._target_velocity) * planner._planned_horizon
    end_p = lo if not (ep_raw > lo) else (hi if ep_raw > hi else ep_raw)
    ego_fp = ego_state.car_footprint
    q_hw = ego_fp._width / 2
    nearest_res = occupancy_map._fast_planner_corridor_query_nearest_path(
        ego_token=planner._ego_token,
        ego_path=ego_path,
        start_p=start_p,
        end_p=end_p,
        q_half_w=q_hw,
        ego_box=ego_fp.oriented_box,
        cpp_mod=cpp_mod,
    )
    if nearest_res is not None:
        nearest_id, _nearest_agent_polygon, relative_distance = nearest_res
        if planner._red_light_token in nearest_id:
            return planner._get_red_light_leading_idm_state(relative_distance)
        return planner._get_leading_idm_agent(ego_state, unique_observations[nearest_id], relative_distance)
    return planner._get_free_road_leading_idm_state(ego_state, ego_idm_state)


def fast_idm_construct_occupancy_map(
    ego_state: EgoState,
    observation: Any,
    occupancy_map_radius: float,
) -> Tuple[STRTreeOccupancyMap, Dict[str, SceneObject]]:
    """Fast / math_exact radius filter and open-loop box upsert for ``AbstractIDMPlanner``."""
    ec = ego_state.center
    ex = ec.x
    ey = ec.y
    rad = occupancy_map_radius
    exact_mode = is_exact_math_mode()
    unique_observations: Dict[str, SceneObject] = {}
    if exact_mode:
        for detection in observation.tracked_objects.tracked_objects:
            dc = detection._box._center
            if exact_within_radius(float(ex), float(ey), float(dc.x), float(dc.y), float(rad)):
                unique_observations[detection._metadata.track_token] = detection
    else:
        r_tol = 1e-12 * (rad if rad > 1.0 else 1.0)
        hypot = math.hypot
        for detection in observation.tracked_objects.tracked_objects:
            dc = detection._box._center
            dx = ex - dc.x
            dy = ey - dc.y
            d = hypot(dx, dy)
            if abs(d - rad) <= r_tol:
                d = float(np.linalg.norm(ego_state.center.array - detection.center.array))
            if d < rad:
                unique_observations[detection._metadata.track_token] = detection
    occ = STRTreeOccupancyMap({})
    kept = [det for det in unique_observations.values() if det._metadata.track_token is not None]
    occ._fast_upsert_open_loop_boxes(kept, get_fast_sim_cpp_geos())
    return occ, unique_observations


def fast_idm_project_ego_progress(planner: Any, ego_state: EgoState) -> Optional[float]:
    """Project ego center onto ``planner._ego_path_linestring`` in ``math_exact`` or fast Shapely C API."""
    if is_exact_math_mode():
        ec = ego_state.center
        idx_cap = planner._get_ego_path_linestring_exact_index()
        if idx_cap is not None:
            res = exact_polyline_index_project(idx_cap, float(ec.x), float(ec.y))
            if res is not None:
                return res
        ls_xy = planner._get_ego_path_linestring_xy()
        if ls_xy is not None and ls_xy.shape[0] >= 2:
            return exact_polyline_project_point(ls_xy, float(ec.x), float(ec.y))
    if _SHAPELY_LINE_LOCATE_SCALAR is not None and _SHAPELY_POINTS is not None:
        buf = getattr(_PT_BUF_TLS, "buf", None)
        if buf is None:
            buf = np.empty(2, dtype=np.float64)
            _PT_BUF_TLS.buf = buf
        ec = ego_state.center
        buf[0] = ec.x
        buf[1] = ec.y
        return float(_SHAPELY_LINE_LOCATE_SCALAR(planner._ego_path_linestring, _SHAPELY_POINTS(buf, 0)))
    return None


def try_fast_idm_planner_rollout(
    planner: Any,
    base_cls: Type[Any],
    ego_state: EgoState,
    ego_progress: float,
    ego_idm_state: IDMAgentState,
    current_time_point: TimePoint,
    dt_us: int,
    vehicle_parameters: VehicleParameters,
    occupancy_map: Any,
    unique_observations: Dict[str, SceneObject],
) -> Optional[InterpolatedTrajectory]:
    """Fused C++20 ``algo_exact`` / ``math_exact`` rollout for ``AbstractIDMPlanner._get_planned_trajectory``."""
    ego_path = planner._ego_path
    if not (
        planner._planned_trajectory_samples >= 1
        and isinstance(occupancy_map, STRTreeOccupancyMap)
        and ego_path is not None
        and getattr(ego_path, "_fast_enabled", False)
        and type(planner)._get_leading_object is base_cls._get_leading_object
        and type(planner)._get_expanded_ego_path is base_cls._get_expanded_ego_path
        and type(planner)._propagate is base_cls._propagate
        and type(planner)._idm_state_to_ego_state is base_cls._idm_state_to_ego_state
        and type(planner)._get_leading_idm_agent is base_cls._get_leading_idm_agent
        and type(planner)._get_free_road_leading_idm_state is base_cls._get_free_road_leading_idm_state
        and type(planner)._get_red_light_leading_idm_state is base_cls._get_red_light_leading_idm_state
        and is_stock_idm_policy(planner._policy)
        and "_get_leading_object" not in planner.__dict__
        and "_get_expanded_ego_path" not in planner.__dict__
        and "_propagate" not in planner.__dict__
        and "_idm_state_to_ego_state" not in planner.__dict__
        and "_get_leading_idm_agent" not in planner.__dict__
        and "_get_free_road_leading_idm_state" not in planner.__dict__
        and "_get_red_light_leading_idm_state" not in planner.__dict__
    ):
        return None

    exact_mode = is_exact_math_mode()
    if exact_mode:
        cpp_mod = get_fast_sim_cpp()
        rollout_exact = getattr(cpp_mod, "idm_planner_rollout_exact_c", None) if cpp_mod is not None else None
        if rollout_exact is None:
            return None
        fidx = occupancy_map._get_fast_index()
        fidx._sync_mode()
        n_samples = planner._planned_trajectory_samples
        n_tot = n_samples + 1
        times_us = np.empty(n_tot, dtype=np.int64)
        linear = np.empty((n_tot, 8), dtype=np.float64)
        headings = np.empty(n_tot, dtype=np.float64)
        centers = np.empty((n_tot, 2), dtype=np.float64)
        pol = planner._policy
        ego_fp = ego_state.car_footprint
        ec0 = ego_fp._center
        lo = ego_path._start_progress
        hi = ego_path._end_progress
        bp0 = lo if not (ego_progress > lo) else (hi if ego_progress > hi else ego_progress)
        nx0, ny0, nh0 = ego_path._fast_interp_pose(bp0)
        r = float(vehicle_parameters.rear_axle_to_center)
        linear[0, 0] = float(current_time_point.time_us)
        linear[0, 1] = nx0 - r * math.cos(nh0)
        linear[0, 2] = ny0 - r * math.sin(nh0)
        linear[0, 3] = float(ego_idm_state.velocity)
        linear[0, 4:] = 0.0
        headings[0] = nh0
        centers[0, 0] = nx0
        centers[0, 1] = ny0
        pre_cap = getattr(ego_path, "_fast_pre_segs_cap", None)
        q_hw_ego = 0.5 * float(ego_fp._width)
        if pre_cap is None or getattr(ego_path, "_fast_pre_segs_hw", None) != q_hw_ego:
            build_pre = getattr(cpp_mod, "build_precomputed_path_segments_c", None)
            if build_pre is not None:
                pre_cap = build_pre(ego_path._xy_arr, q_hw_ego)
                ego_path._fast_pre_segs_cap = pre_cap
                ego_path._fast_pre_segs_hw = q_hw_ego
        times_list, needs_unwrap = rollout_exact(
            n_samples,
            float(planner._planned_trajectory_sample_interval),
            int(current_time_point.time_us),
            float(ego_progress),
            float(ego_idm_state.velocity),
            float(ec0.x),
            float(ec0.y),
            float(ec0.heading),
            float(ego_fp._width),
            float(ego_fp._length),
            r,
            float(pol._target_velocity),
            float(pol._min_gap_to_lead_agent),
            float(pol._headway_time),
            float(pol._accel_max),
            float(pol._decel_max),
            float(planner._planned_horizon),
            ego_path._progress_arr,
            ego_path._xy_arr,
            getattr(ego_path, "_h_raw_arr", ego_path._h_unwrapped_arr),
            lo,
            hi,
            len(fidx.ids),
            fidx._cpp_state,
            planner._red_light_token,
            unique_observations,
            Agent,
            times_us,
            linear,
            headings,
            centers,
            pre_cap,
            planner._ego_token,
            fidx._exact_cache_cap,
        )
        return build_lazy_rollout_trajectory(
            InterpolatedTrajectory,
            None,
            times_us,
            times_list,
            linear,
            headings,
            centers,
            needs_unwrap,
            vehicle_parameters,
            current_time_point,
        )

    cpp_mod = get_fast_sim_cpp_geos()
    rollout_c = getattr(cpp_mod, "idm_planner_rollout_c", None) if cpp_mod is not None else None
    if rollout_c is None:
        return None
    fidx = occupancy_map._get_fast_index()
    fidx._sync_mode()
    n_samples = planner._planned_trajectory_samples
    n_tot = n_samples + 1
    times_us = np.empty(n_tot, dtype=np.int64)
    linear = np.empty((n_tot, 8), dtype=np.float64)
    headings = np.empty(n_tot, dtype=np.float64)
    centers = np.empty((n_tot, 2), dtype=np.float64)
    pol = planner._policy
    ego_fp = ego_state.car_footprint
    ec0 = ego_fp._center
    res = rollout_c(
        ego_path._progress_arr,
        ego_path._xy_arr,
        ego_path._h_unwrapped_arr,
        ego_path._start_progress,
        ego_path._end_progress,
        ego_progress,
        float(ego_idm_state.velocity),
        int(current_time_point.time_us),
        dt_us,
        float(planner._planned_trajectory_sample_interval),
        float(planner._planned_horizon),
        float(pol._target_velocity),
        float(pol._min_gap_to_lead_agent),
        float(pol._headway_time),
        float(pol._accel_max),
        float(pol._decel_max),
        float(ec0.x),
        float(ec0.y),
        float(ec0.heading),
        float(ego_fp._width),
        float(ego_fp._length),
        float(vehicle_parameters.rear_axle_to_center),
        n_samples,
        len(fidx.ids),
        planner._ego_token,
        planner._red_light_token,
        fidx._cpp_state,
        unique_observations,
        Agent,
        np.hypot,
        times_us,
        linear,
        headings,
        centers,
        0.005,
    )
    if len(res) == 3:
        times_list, needs_unwrap, lazy_delta = res
        fidx.lazy_count += lazy_delta
        return build_lazy_rollout_trajectory(
            InterpolatedTrajectory,
            None,
            times_us,
            times_list,
            linear,
            headings,
            centers,
            needs_unwrap,
            vehicle_parameters,
            current_time_point,
        )
    # Exact distance tie: apply lazy_delta and fall back cleanly to Python loop
    fidx.lazy_count += res[1]
    return None


def fast_idm_state_to_ego_state(
    ego_path: Any,
    idm_state: IDMAgentState,
    time_point: TimePoint,
    vehicle_parameters: VehicleParameters,
) -> EgoState:
    """Construct ``EgoState`` directly from ``IDMAgentState`` without redundant validation/numpy allocations."""
    lo = ego_path._start_progress
    hi = ego_path._end_progress
    p = idm_state.progress
    bp = lo if not (p > lo) else (hi if p > hi else p)
    nx, ny, nh = ego_path._fast_interp_pose(bp)
    r = float(vehicle_parameters.rear_axle_to_center)
    neg_r = -r
    cf = _CF_NEW(CarFootprint)
    cf._center = StateSE2(nx, ny, nh)
    cf._width = vehicle_parameters.width
    cf._length = vehicle_parameters.length
    cf._height = vehicle_parameters.height
    cf._vehicle_parameters = vehicle_parameters
    cf.__dict__["rear_axle"] = StateSE2(nx + neg_r * math.cos(nh), ny + neg_r * math.sin(nh), nh)

    v_vec = _VEC_NEW(StateVector2D)
    v_vec._x = float(idm_state.velocity) + (-0.0)
    v_vec._y = 0.0
    v_vec._array = None
    a_vec = _VEC_NEW(StateVector2D)
    a_vec._x = 0.0
    a_vec._y = 0.0
    a_vec._array = None

    ndyn = _DCS_NEW(DynamicCarState)
    ndyn._rear_axle_to_center_dist = r
    ndyn._angular_velocity = 0.0
    ndyn._angular_acceleration = 0.0
    ndyn._rear_axle_velocity_2d = v_vec
    ndyn._rear_axle_acceleration_2d = a_vec
    ndyn._tire_steering_rate = 0.0

    ego = _EGO_NEW(EgoState)
    ego._car_footprint = cf
    ego._dynamic_car_state = ndyn
    ego._tire_steering_angle = 0.0
    ego._is_in_auto_mode = True
    ego._time_point = time_point
    return ego


def fast_build_idm_agent_state(agent: Any, progress: float, exact_mode: bool) -> Agent:
    """Fast-path ``Agent`` instantiation for ``IDMAgent._get_agent_at_progress``."""
    px, py, ph = agent._path._fast_interp_pose(progress)
    pose = StateSE2(px, py, ph)
    box = _BOX_NEW(OrientedBox)
    box._center = pose
    box._length = agent._fast_length
    box._width = agent._fast_width
    box._height = agent._fast_height
    vel = _VEC_NEW(StateVector2D)
    v = agent._state.velocity
    vel._x = v * math.cos(ph)
    vel._y = v * math.sin(ph)
    vel._array = None
    ag = _AGENT_NEW(Agent)
    ag._initial_time_stamp = agent._fast_initial_ts
    ag._predictions = []
    ag._past_trajectory = None
    ag._metadata = agent._initial_state.metadata
    ag.instance_token = None
    ag._tracked_object_type = agent._initial_state.tracked_object_type
    ag._box = box
    ag._velocity = vel
    ag._angular_velocity = None
    agent._fast_pose_x = px
    agent._fast_pose_y = py
    agent._fast_pose_h = ph
    agent._full_agent_state = ag
    agent._requires_state_update = False
    agent._fast_state_exact = exact_mode
    return ag


def exact_outside_radius(ax: float, ay: float, ex: float, ey: float, radius: float) -> bool:
    """Return True iff Euclidean distance ``hypot(ax - ex, ay - ey) > radius`` in 106-bit DD."""
    r_f = float(radius)
    if r_f < 0.0:
        return True
    if math.isinf(r_f):
        return False
    dx = ax - ex
    dy = ay - ey
    m = max(abs(dx), abs(dy), r_f)
    exp = 0
    if math.isfinite(m) and (m > 1e140 or (0.0 < m < 1e-140)):
        _, exp = math.frexp(m)
    ax_s = math.ldexp(float(ax), -exp) if exp else float(ax)
    ay_s = math.ldexp(float(ay), -exp) if exp else float(ay)
    ex_s = math.ldexp(float(ex), -exp) if exp else float(ex)
    ey_s = math.ldexp(float(ey), -exp) if exp else float(ey)
    r_s = math.ldexp(r_f, -exp) if exp else r_f
    dx_dd = _dd_two_sum(ax_s, -ex_s)
    dy_dd = _dd_two_sum(ay_s, -ey_s)
    dx2 = _dd_mul(dx_dd[0], dx_dd[1], dx_dd[0], dx_dd[1])
    dy2 = _dd_mul(dy_dd[0], dy_dd[1], dy_dd[0], dy_dd[1])
    d2 = _dd_add(dx2[0], dx2[1], dy2[0], dy2[1])
    r2 = _dd_two_prod(r_s, r_s)
    return _dd_gt(d2, r2)


def fast_filter_idm_agents_out_of_range(
    agents: Dict[str, Any],
    agent_occupancy: Any,
    ego_state: EgoState,
    radius: float,
) -> None:
    """Fast / math_exact out-of-range filter for ``IDMAgentManager._filter_agents_out_of_range``."""
    ec = ego_state.center
    ex = ec.x
    ey = ec.y
    exact_mode = is_exact_math_mode()
    r_tol = (
        1e-12 * max(float(radius), abs(float(ex)), abs(float(ey)), 1.0)
        if exact_mode
        else 1e-12 * (radius if radius > 1.0 else 1.0)
    )
    hypot = math.hypot
    remove_tokens: List[str] = []
    for tok, agent in agents.items():
        if not agent._requires_state_update and agent._fast_state_exact == exact_mode:
            ax = agent._fast_pose_x
            ay = agent._fast_pose_y
        else:
            ac = agent.to_se2()
            ax = ac.x
            ay = ac.y
        dx = ax - ex
        dy = ay - ey
        d = hypot(dx, dy)
        if exact_mode:
            if abs(d - radius) <= r_tol:
                is_out = exact_outside_radius(ax, ay, ex, ey, radius)
            else:
                is_out = d > radius
            if is_out:
                remove_tokens.append(tok)
        else:
            if abs(d - radius) <= r_tol:
                d = float(np.sqrt(dx * dx + dy * dy))
            if d > radius:
                remove_tokens.append(tok)
    if remove_tokens:
        agent_occupancy.remove(remove_tokens)
        for token in remove_tokens:
            agents.pop(token)
