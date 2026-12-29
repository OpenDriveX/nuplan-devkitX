"""IDM corridor propagation (batched algo_exact/math_exact and single-agent fallback)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np

from nuplan._fast.config import is_exact_math_mode
from nuplan._fast.exact_corridor_py import build_corridor_from_path_range_py
from nuplan._fast.exact_math import _angle_diff_exact
from nuplan._fast.occupancy_index import _CORRIDOR_EPS, _IDM_CLS_TUPLE, _IDM_EXACT_CLS_TUPLE
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.geometry.compute import principal_value


def fast_propagate_idm_agents_batch_algo(
    batch_items: List[Tuple[Any, ...]],
    agents: Dict[str, Any],
    ego_spd: float,
    ego_ra_h: float,
    tspan: float,
    occ: Any,
    cpp_mod: Any,
) -> None:
    """Propagate a contiguous batch of algo_exact IDM agents in one C++20 call (Euler IDM + ExactCorridorCache)."""
    fidx = occ._fast_index
    fidx._sync_mode(1)
    exact_cap = fidx.get_exact_cache_cap(cpp_mod)
    lazy_delta = cpp_mod.idm_propagate_agents_batch_algo_c(
        batch_items,
        ego_spd,
        ego_ra_h,
        tspan,
        len(fidx.ids),
        agents,
        _IDM_EXACT_CLS_TUPLE,
        fidx.id_to_slot,
        fidx._cpp_state,
        exact_cap,
        fidx.order_seq,
    )
    fidx.version += len(batch_items)
    fidx.lazy_count += lazy_delta



def fast_propagate_idm_agents_batch_exact(
    batch_items: List[Tuple[Any, ...]],
    agents: Dict[str, Any],
    ego_spd: float,
    ego_ra_h: float,
    tspan: float,
    occ: Any,
    cpp_mod: Any,
) -> None:
    """Propagate a contiguous batch of exact-mode IDM agents in one C++20 call with ExactCorridorCache."""
    fidx = occ._fast_index
    fidx._sync_mode(2)
    exact_cap = fidx.get_exact_cache_cap(cpp_mod)
    lazy_delta = cpp_mod.idm_propagate_agents_batch_exact_c(
        batch_items,
        ego_spd,
        ego_ra_h,
        tspan,
        len(fidx.ids),
        agents,
        _IDM_EXACT_CLS_TUPLE,
        fidx.id_to_slot,
        fidx._cpp_state,
        exact_cap,
    )
    fidx.version += len(batch_items)
    fidx.lazy_count += lazy_delta


def fast_propagate_idm_corridor_step(
    agent_token: str,
    agent: Any,
    agents: Dict[str, Any],
    ego_state: EgoState,
    tspan: float,
    occ: Any,
    cpp_mod: Any,
    lead_state_cls: Type[Any],
    exact_mode: Optional[bool] = None,
    ego_spd: Optional[float] = None,
    ego_ra_h: Optional[float] = None,
) -> None:
    """Execute one C++ corridor-prefiltered IDM agent propagation and lazy occupancy upsert."""
    if exact_mode is None:
        exact_mode = is_exact_math_mode()

    if exact_mode and occ._fast_index is not None and hasattr(cpp_mod, "idm_propagate_agents_batch_exact_c"):
        speed_limit = agent._route[-1].speed_limit_mps
        if speed_limit is not None and speed_limit > 0.0:
            agent._policy._target_velocity = speed_limit
        path = agent._path
        if ego_spd is None or ego_ra_h is None:
            ego_vel = ego_state._dynamic_car_state._rear_axle_velocity_2d
            evx = float(ego_vel._x)
            evy = float(ego_vel._y)
            ego_spd = abs(evx) if evy == 0.0 else math.hypot(evx, evy)
            ego_ra_h = float(ego_state.rear_axle.heading)
        pre_cap = getattr(path, "_fast_pre_segs_cap", None)
        q_hw_ag = agent._fast_half_w
        if pre_cap is None or getattr(path, "_fast_pre_segs_hw", None) != q_hw_ag:
            build_pre = getattr(cpp_mod, "build_precomputed_path_segments_c", None)
            if build_pre is not None:
                pre_cap = build_pre(path._xy_arr, q_hw_ag)
                path._fast_pre_segs_cap = pre_cap
                path._fast_pre_segs_hw = q_hw_ag
        lazy_tag = getattr(agent, "_fast_lazy_tag", None)
        if lazy_tag is None:
            lazy_tag = ("idm_agent", agent)
            agent._fast_lazy_tag = lazy_tag
        fast_propagate_idm_agents_batch_exact(
            [
                (
                    agent_token,
                    agent,
                    path._progress_arr,
                    path._xy_arr,
                    getattr(path, "_h_raw_arr", path._h_unwrapped_arr),
                    pre_cap,
                    lazy_tag,
                )
            ],
            agents,
            ego_spd,
            ego_ra_h,
            tspan,
            occ,
            cpp_mod,
        )
        return

    nearest_res = occ._fast_corridor_query_nearest_path(
        agent_token=agent_token,
        agent=agent,
        q_half_w=agent._fast_half_w,
        cpp_mod=cpp_mod,
    )
    if nearest_res is not None:
        nearest_id, _nearest_agent_polygon, relative_distance = nearest_res
        agent_heading = agent._fast_get_heading()
        if "ego" in nearest_id:
            ego_velocity = ego_state._dynamic_car_state._rear_axle_velocity_2d
            vx = float(ego_velocity._x)
            vy = float(ego_velocity._y)
            longitudinal_velocity = abs(vx) if vy == 0.0 else float(np.hypot(vx, vy))
            relative_heading = (
                _angle_diff_exact(float(ego_state.rear_axle.heading), float(agent_heading))
                if exact_mode
                else principal_value(ego_state.rear_axle.heading - agent_heading)
            )
        elif "stop_line" in nearest_id:
            longitudinal_velocity = 0.0
            relative_heading = 0.0
        elif nearest_id in agents:
            nearest_agent = agents[nearest_id]
            longitudinal_velocity = nearest_agent._state.velocity
            relative_heading = (
                _angle_diff_exact(float(nearest_agent._fast_get_heading()), float(agent_heading))
                if exact_mode
                else principal_value(nearest_agent._fast_get_heading() - agent_heading)
            )
        else:
            longitudinal_velocity = 0.0
            relative_heading = 0.0
        projected_velocity = float(longitudinal_velocity * math.cos(relative_heading) + 0.0)
        length_rear = 0
    else:
        projected_velocity = 0.0
        relative_distance = agent._fast_path_end - agent._state.progress
        length_rear = agent._fast_half_l

    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy

    can_fast_prop = (
        type(agent) is IDMAgent
        and "propagate" not in agent.__dict__
        and type(agent._policy) is IDMPolicy
        and "solve_forward_euler_idm_policy" not in agent._policy.__dict__
    )
    post_c = getattr(cpp_mod, "idm_post_step_upsert_c", None) if (not exact_mode and can_fast_prop) else None
    if post_c is not None and occ._fast_index is not None:
        speed_limit = agent._route[-1].speed_limit_mps
        if speed_limit is not None and speed_limit > 0.0:
            agent._policy._target_velocity = speed_limit
        pol = agent._policy
        path = agent._path
        fidx = occ._fast_index
        res = post_c(
            agent_token,
            path._progress_arr,
            path._xy_arr,
            path._h_unwrapped_arr,
            agent._state.progress,
            agent._state.velocity,
            agent._fast_path_start,
            agent._fast_path_end,
            pol._target_velocity,
            pol._min_gap_to_lead_agent,
            pol._headway_time,
            pol._accel_max,
            pol._decel_max,
            relative_distance,
            projected_velocity,
            float(length_rear),
            tspan,
            agent._fast_width,
            agent._fast_length,
            agent._fast_height,
            agent._fast_path_version,
            agent._fast_proj_spec_key,
            agent._fast_proj_spec_val,
            agent._fast_proj_fp_key,
            agent._fast_proj_fp_val,
            agent._fast_static_tuple,
            _IDM_CLS_TUPLE,
            fidx._cpp_upsert_state,
            _CORRIDOR_EPS,
        )
        if res is not None:
            new_p, new_v, px, py, ph, ag, spec_key, spec_val, lazy_delta = res
            agent._state.progress = new_p
            agent._state.velocity = new_v
            agent._fast_pose_x = px
            agent._fast_pose_y = py
            agent._fast_pose_h = ph
            agent._full_agent_state = ag
            agent._requires_state_update = False
            agent._fast_state_exact = False
            agent._fast_proj_spec_key = spec_key
            agent._fast_proj_spec_val = spec_val
            fidx.version += 1
            fidx.lazy_count += lazy_delta
            return

    if can_fast_prop:
        agent._fast_propagate_scalar(relative_distance, projected_velocity, length_rear, tspan)
    else:
        agent.propagate(
            lead_state_cls(progress=relative_distance, velocity=projected_velocity, length_rear=length_rear),
            tspan,
        )
    pts_xy, half_w, box, poly_holder = agent._fast_get_projected_footprint_spec(cpp_mod)
    occ._fast_upsert_idm(agent_token, pts_xy, half_w, box, poly_holder, cpp_mod)
    if exact_mode and cpp_mod is None and occ._fast_index is not None:
        # Build local-origin ExactCorridorPy directly from path knots (zero UTM ULP loss on trimmed endpoints)
        fidx = occ._fast_index
        slot = fidx.id_to_slot.get(agent_token)
        if slot is not None:
            p = agent._state.progress
            v = agent._state.velocity
            hl = agent._fast_half_l
            lo = agent._fast_path_start
            hi = agent._fast_path_end
            p0 = p - hl
            p1 = p + hl + v * agent._policy._headway_time
            sp = lo if not (p0 > lo) else (hi if p0 > hi else p0)
            ep = lo if not (p1 > lo) else (hi if p1 > hi else p1)
            path = agent._path
            corr = build_corridor_from_path_range_py(path._progress_list, path._xy_arr, sp, ep, half_w, False)
            if corr.seg_obbs:
                py_cache = getattr(fidx, "_py_corr_cache", None)
                if py_cache is None:
                    py_cache = {}
                    fidx._py_corr_cache = py_cache
                py_cache[slot] = (np.ascontiguousarray(pts_xy, dtype=np.float64).tobytes(), half_w, corr)
