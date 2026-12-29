import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import numpy.typing as npt
from shapely.geometry.base import CAP_STYLE

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import _angle_diff_exact
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.idm import fast_filter_idm_agents_out_of_range
from nuplan._fast.occupancy import (
    fast_propagate_idm_agents_batch_algo,
    fast_propagate_idm_agents_batch_exact,
    fast_propagate_idm_corridor_step,
)
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects import TrackedObject, TrackedObjects
from nuplan.common.geometry.transform import rotate_angle
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.abstract_map_objects import StopLine
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusType
from nuplan.planning.metrics.utils.expert_comparisons import principal_value
from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMLeadAgentState
from nuplan.planning.simulation.observation.idm.utils import path_to_linestring
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.occupancy_map.abstract_occupancy_map import OccupancyMap
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

UniqueIDMAgents = Dict[str, IDMAgent]


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported module attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    return __getattr__(name)


def __getattr__(name: str) -> Any:
    if name == "cdist":
        from scipy.spatial.distance import cdist

        globals()["cdist"] = cdist
        return cdist
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"cdist"})


class IDMAgentManager:
    """IDM smart-agents manager."""

    def __init__(self, agents: UniqueIDMAgents, agent_occupancy: OccupancyMap, map_api: AbstractMap):
        """
        Constructor for IDMAgentManager.
        :param agents: A dictionary pairing the agent's token to it's IDM representation.
        :param agent_occupancy: An occupancy map describing the spatial relationship between agents.
        :param map_api: AbstractMap API
        """
        self.agents: UniqueIDMAgents = agents
        self.agent_occupancy = agent_occupancy
        self._map_api = map_api

    def propagate_agents(
        self,
        ego_state: EgoState,
        tspan: float,
        iteration: int,
        traffic_light_status: Dict[TrafficLightStatusType, List[str]],
        open_loop_detections: List[TrackedObject],
        radius: float,
    ) -> None:
        """
        Propagate each active agent forward in time.

        :param ego_state: the ego's current state in the simulation.
        :param tspan: the interval of time to simulate.
        :param iteration: the simulation iteration.
        :param traffic_light_status: {traffic_light_status: lane_connector_ids} A dictionary containing traffic light information.
        :param open_loop_detections: A list of open loop detections the IDM agents should be responsive to.
        :param radius: [m] The radius around the ego state
        """
        fast_mode = is_fast_enabled()
        exact_mode = is_exact_math_mode() if fast_mode else False
        cpp_mod = get_fast_sim_cpp() if fast_mode else None
        use_cpp_corridor = (cpp_mod is not None or exact_mode) and isinstance(self.agent_occupancy, STRTreeOccupancyMap)

        if use_cpp_corridor:
            occ: STRTreeOccupancyMap = self.agent_occupancy  # type: ignore[assignment]
            occ._fast_upsert_box("ego", ego_state.car_footprint.oriented_box)
            track_ids = occ._fast_upsert_open_loop_boxes(open_loop_detections, cpp_mod)
            ego_vel = ego_state._dynamic_car_state._rear_axle_velocity_2d
            evx = float(ego_vel._x)
            evy = float(ego_vel._y)
            ego_spd = abs(evx) if evy == 0.0 else math.hypot(evx, evy)
            ego_ra_h = float(ego_state.rear_axle.heading)
        else:
            self.agent_occupancy.set("ego", ego_state.car_footprint.geometry)
            track_ids = []
            for track in open_loop_detections:
                track_ids.append(track.track_token)
                self.agent_occupancy.insert(track.track_token, track.box.geometry)
            ego_spd = 0.0
            ego_ra_h = 0.0

        self._filter_agents_out_of_range(ego_state, radius)

        red_raw = traffic_light_status.get(TrafficLightStatusType.RED) if fast_mode else None
        green_raw = traffic_light_status.get(TrafficLightStatusType.GREEN) if fast_mode else None
        red_lc_set: Optional[Set[str]] = set(red_raw) if red_raw is not None else None
        green_lc_set: Optional[Set[str]] = set(green_raw) if green_raw is not None else None
        batch_fn = (
            fast_propagate_idm_agents_batch_exact
            if exact_mode
            else fast_propagate_idm_agents_batch_algo
        )
        batch_cpp_name = "idm_propagate_agents_batch_exact_c" if exact_mode else "idm_propagate_agents_batch_algo_c"
        use_cpp_batch = (
            use_cpp_corridor
            and getattr(occ, "_fast_index", None) is not None
            and hasattr(cpp_mod, batch_cpp_name)
        )
        batch_items: List[Tuple[Any, ...]] = []
        build_pre = getattr(cpp_mod, "build_precomputed_path_segments_c", None) if use_cpp_batch else None

        for agent_token, agent in self.agents.items():
            if fast_mode:
                if agent._start_iteration > iteration or agent._path is None:
                    continue
                path = agent._path
                if (
                    not path._fast_enabled
                    or (agent._fast_path_end - agent._state.progress)
                    < agent._minimum_path_length + agent._policy._target_velocity * agent._policy._headway_time
                ):
                    agent.plan_route(traffic_light_status, green_lc_set=green_lc_set, red_lc_set=red_lc_set)
                    path = agent._path
                stop_lines = (
                    []
                    if (red_lc_set is not None and not red_lc_set)
                    else self._get_relevant_stop_lines(agent, traffic_light_status, red_lc_set=red_lc_set)
                )
            else:
                if not (agent.is_active(iteration) and agent.has_valid_path()):
                    continue
                agent.plan_route(traffic_light_status)
                stop_lines = self._get_relevant_stop_lines(agent, traffic_light_status, red_lc_set=red_lc_set)
                path = agent._path

            can_fast_prop = (
                type(agent) is IDMAgent
                and "propagate" not in agent.__dict__
                and type(agent._policy) is IDMPolicy
                and "solve_forward_euler_idm_policy" not in agent._policy.__dict__
            )
            if use_cpp_batch and can_fast_prop and path._fast_enabled:
                speed_limit = agent._route[-1].speed_limit_mps
                if speed_limit is not None and speed_limit > 0.0:
                    agent._policy._target_velocity = speed_limit
                cached_batch = getattr(agent, "_fast_batch_cache", None)
                if (
                    cached_batch is not None
                    and cached_batch[0] is path
                    and cached_batch[1] == exact_mode
                    and cached_batch[2] == agent._fast_half_w
                ):
                    item = cached_batch[3]
                else:
                    pre_cap = getattr(path, "_fast_pre_segs_cap", None)
                    q_hw_ag = agent._fast_half_w
                    if pre_cap is None or getattr(path, "_fast_pre_segs_hw", None) != q_hw_ag:
                        if build_pre is not None:
                            pre_cap = build_pre(path._xy_arr, q_hw_ag)
                            path._fast_pre_segs_cap = pre_cap
                            path._fast_pre_segs_hw = q_hw_ag
                    lazy_tag = getattr(agent, "_fast_lazy_tag", None)
                    if lazy_tag is None:
                        lazy_tag = ("idm_agent", agent)
                        agent._fast_lazy_tag = lazy_tag
                    h_arr_use = (
                        getattr(path, "_h_raw_arr", path._h_unwrapped_arr)
                        if exact_mode
                        else path._h_unwrapped_arr
                    )
                    item = (
                        agent_token,
                        agent,
                        path._progress_arr,
                        path._xy_arr,
                        h_arr_use,
                        pre_cap,
                        lazy_tag,
                    )
                    agent._fast_batch_cache = (path, exact_mode, q_hw_ag, item)
                if not stop_lines:
                    batch_items.append(item)
                    continue
                if batch_items:
                    batch_fn(batch_items, self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
                    batch_items.clear()
                inactive_stop_line_tokens = self._insert_stop_lines_into_occupancy_map(stop_lines)
                batch_fn([item], self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
                if inactive_stop_line_tokens:
                    self.agent_occupancy.remove(inactive_stop_line_tokens)
                continue

            if batch_items:
                batch_fn(batch_items, self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
                batch_items.clear()

            # Keep track of the stop lines that were inserted. This is to remove them for each agent
            inactive_stop_line_tokens = self._insert_stop_lines_into_occupancy_map(stop_lines)

            if use_cpp_corridor and path._fast_enabled:
                fast_propagate_idm_corridor_step(
                    agent_token,
                    agent,
                    self.agents,
                    ego_state,
                    tspan,
                    occ,
                    cpp_mod,
                    IDMLeadAgentState,
                    exact_mode=exact_mode,
                    ego_spd=ego_spd,
                    ego_ra_h=ego_ra_h,
                )
                if inactive_stop_line_tokens:
                    self.agent_occupancy.remove(inactive_stop_line_tokens)
                continue

            # Check for agents that intersects THIS agent's path
            if fast_mode:
                intersecting_agents = self.agent_occupancy.intersects(agent._fast_get_path_to_go_buffer())
            else:
                agent_path = path_to_linestring(agent.get_path_to_go())
                intersecting_agents = self.agent_occupancy.intersects(
                    agent_path.buffer((agent.width / 2), cap_style=CAP_STYLE.flat)
                )
            assert intersecting_agents.contains(agent_token), "Agent's baseline does not intersect the agent itself"

            # Checking if there are agents intersecting THIS agent's baseline.
            # Hence, we are checking for at least 2 intersecting agents.
            if intersecting_agents.size > 1:
                nearest_id, nearest_agent_polygon, relative_distance = intersecting_agents.get_nearest_entry_to(
                    agent_token
                )
                agent_heading = agent.to_se2().heading

                if "ego" in nearest_id:
                    ego_velocity = ego_state.dynamic_car_state.rear_axle_velocity_2d
                    longitudinal_velocity = np.hypot(ego_velocity.x, ego_velocity.y)
                    relative_heading = (
                        _angle_diff_exact(float(ego_state.rear_axle.heading), float(agent_heading))
                        if exact_mode
                        else principal_value(ego_state.rear_axle.heading - agent_heading)
                    )
                elif 'stop_line' in nearest_id:
                    longitudinal_velocity = 0.0
                    relative_heading = 0.0
                elif nearest_id in self.agents:
                    nearest_agent = self.agents[nearest_id]
                    longitudinal_velocity = nearest_agent.velocity
                    relative_heading = (
                        _angle_diff_exact(float(nearest_agent.to_se2().heading), float(agent_heading))
                        if exact_mode
                        else principal_value(nearest_agent.to_se2().heading - agent_heading)
                    )
                else:
                    longitudinal_velocity = 0.0
                    relative_heading = 0.0

                # take the longitudinal component of the projected velocity
                if fast_mode:
                    projected_velocity = float(longitudinal_velocity * math.cos(relative_heading) + 0.0)
                else:
                    projected_velocity = rotate_angle(StateSE2(longitudinal_velocity, 0, 0), relative_heading).x

                # relative_distance already takes the vehicle dimension into account.
                # Therefore there is no need to pass in the length_rear.
                length_rear = 0
            else:
                # Free road case: no leading vehicle
                projected_velocity = 0.0
                relative_distance = agent.get_progress_to_go()
                length_rear = agent.length / 2

            agent.propagate(
                IDMLeadAgentState(progress=relative_distance, velocity=projected_velocity, length_rear=length_rear),
                tspan,
            )
            self.agent_occupancy.set(agent_token, agent.projected_footprint)
            self.agent_occupancy.remove(inactive_stop_line_tokens)
        if batch_items:
            batch_fn(batch_items, self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
            batch_items.clear()
        self.agent_occupancy.remove(track_ids)

    def get_active_agents(self, iteration: int, num_samples: int, sampling_time: float) -> DetectionsTracks:
        """
        Returns all agents as DetectionsTracks.
        :param iteration: the current simulation iteration.
        :param num_samples: number of elements to sample.
        :param sampling_time: [s] time interval of sequence to sample from.
        :return: agents as DetectionsTracks.
        """
        if is_fast_enabled():
            exact_mode = is_exact_math_mode()
            return DetectionsTracks(
                TrackedObjects(
                    [
                        agent._full_agent_state
                        if (
                            not agent._requires_state_update
                            and agent._full_agent_state is not None
                            and agent._fast_state_exact == exact_mode
                            and (not exact_mode or not (num_samples and sampling_time))
                            and (agent._path is None or not agent._full_agent_state._predictions)
                        )
                        else agent.get_agent_with_planned_trajectory(num_samples, sampling_time)
                        for agent in self.agents.values()
                        if agent._start_iteration <= iteration
                    ]
                )
            )
        return DetectionsTracks(
            TrackedObjects(
                [
                    agent.get_agent_with_planned_trajectory(num_samples, sampling_time)
                    for agent in self.agents.values()
                    if agent.is_active(iteration)
                ]
            )
        )

    def _filter_agents_out_of_range(self, ego_state: EgoState, radius: float = 100) -> None:
        """
        Filter out agents that are out of range.
        :param ego_state: The ego state used as the center of the given radius
        :param radius: [m] The radius around the ego state
        """
        if len(self.agents) == 0:
            return

        if is_fast_enabled():
            fast_filter_idm_agents_out_of_range(self.agents, self.agent_occupancy, ego_state, radius)
            return

        cdist = _get_lazy_attr("cdist")

        agents: npt.NDArray[np.int32] = np.array([agent.to_se2().point.array for agent in self.agents.values()])
        distances = cdist(np.expand_dims(ego_state.center.point.array, axis=0), agents)
        remove_indices = np.argwhere(distances.flatten() > radius)
        remove_tokens = np.array(list(self.agents.keys()))[remove_indices.flatten()]

        # Remove agents which are out of scope
        self.agent_occupancy.remove(remove_tokens)
        for token in remove_tokens:
            self.agents.pop(token)

    def _get_relevant_stop_lines(
        self,
        agent: IDMAgent,
        traffic_light_status: Dict[TrafficLightStatusType, List[str]],
        red_lc_set: Optional[Set[str]] = None,
    ) -> List[StopLine]:
        """
        Retrieve the stop lines that are affecting the given agent.
        :param agent: The IDM agent of interest.
        :param traffic_light_status: {traffic_light_status: lane_connector_ids} A dictionary containing traffic light information.
        :return: A list of stop lines associated with the given traffic light status.
        """
        if red_lc_set is not None:
            if not red_lc_set:
                return []
            relevant_lane_connectors = [segment.id for segment in agent._route if segment.id in red_lc_set]
            if not relevant_lane_connectors:
                return []
            if len(relevant_lane_connectors) > 1:
                uniq = set(relevant_lane_connectors)
                if len(uniq) == 1:
                    relevant_lane_connectors = list(uniq)
                else:
                    # Match exact upstream set-intersection hash-table iteration order when >= 2 red lights hit.
                    relevant_lane_connectors = list({segment.id for segment in agent._route} & red_lc_set)
        else:
            relevant_lane_connectors = list(
                {segment.id for segment in agent.get_route()} & set(traffic_light_status[TrafficLightStatusType.RED])
            )
        lane_connectors = [
            self._map_api.get_map_object(lc_id, SemanticMapLayer.LANE_CONNECTOR) for lc_id in relevant_lane_connectors
        ]
        return [stop_line for lc in lane_connectors if lc for stop_line in lc.stop_lines]

    def _insert_stop_lines_into_occupancy_map(self, stop_lines: List[StopLine]) -> List[str]:
        """
        Insert stop lines into the occupancy map.
        :param stop_lines: A list of stop lines to be inserted.
        :return: A list of token corresponding to the inserted stop lines.
        """
        if not stop_lines:
            return []
        stop_line_tokens: List[str] = []
        occ = self.agent_occupancy
        fidx = getattr(occ, "_fast_index", None) if is_fast_enabled() else None
        for stop_line in stop_lines:
            stop_line_token = getattr(stop_line, "_fast_sl_token", None)
            if stop_line_token is None:
                stop_line_token = f"stop_line_{stop_line.id}"
                try:
                    setattr(stop_line, "_fast_sl_token", stop_line_token)
                except Exception:
                    pass
            if not occ.contains(stop_line_token):
                poly = stop_line.polygon
                if fidx is not None:
                    b = getattr(stop_line, "_fast_poly_bounds", None)
                    if b is None:
                        b = poly.bounds
                        try:
                            setattr(stop_line, "_fast_poly_bounds", b)
                        except Exception:
                            pass
                    occ._geom_map[stop_line_token] = poly
                    fidx.upsert_geom(stop_line_token, poly, bounds=b)
                else:
                    occ.set(stop_line_token, poly)
                stop_line_tokens.append(stop_line_token)

        return stop_line_tokens
