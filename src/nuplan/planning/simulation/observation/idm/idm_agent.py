import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import CAP_STYLE
from shapely.ops import unary_union

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.idm import fast_build_idm_agent_state, is_stock_idm_policy, step_idm_policy_fast
from nuplan._fast.occupancy import fast_flat_buffer_linestring, fast_union_pair
from nuplan._fast.trajectory import _alloc_k2_f64
from nuplan.common.actor_state.agent import Agent, PredictedTrajectory
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import ProgressStateSE2, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.waypoint import Waypoint
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState, IDMLeadAgentState
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
from nuplan.planning.simulation.path.utils import trim_path, trim_path_up_to_progress


@dataclass(frozen=True)
class IDMInitialState:
    """Initial state of IDMAgent."""

    metadata: SceneObjectMetadata
    tracked_object_type: TrackedObjectType
    box: OrientedBox
    velocity: StateVector2D
    path_progress: float
    predictions: Optional[List[PredictedTrajectory]]


class IDMAgent:
    """IDM smart-agent."""

    def __init__(
        self,
        start_iteration: int,
        initial_state: IDMInitialState,
        route: List[LaneGraphEdgeMapObject],
        policy: IDMPolicy,
        minimum_path_length: float,
        max_route_len: int = 5,
    ):
        """
        Constructor for IDMAgent.
        :param start_iteration: scenario iteration where agent first appeared
        :param initial_state: agent initial state
        :param route: agent initial route plan
        :param policy: policy controlling the agent behavior
        :param minimum_path_length: [m] The minimum path length
        :param max_route_len: The max number of route elements to store
        """
        self._start_iteration = start_iteration  # scenario iteration where agent first appears
        self._initial_state = initial_state
        self._state = IDMAgentState(initial_state.path_progress, initial_state.velocity.x)
        self._route: Deque[LaneGraphEdgeMapObject] = deque(route, maxlen=max_route_len)
        self._path = self._convert_route_to_path()
        self._policy = policy
        self._minimum_path_length = minimum_path_length
        self._size = (initial_state.box.width, initial_state.box.length, initial_state.box.height)
        self._fast_width: float = float(initial_state.box._width)
        self._fast_length: float = float(initial_state.box._length)
        self._fast_height: float = float(initial_state.box._height)
        self._fast_half_w: float = self._fast_width / 2.0
        self._fast_half_l: float = self._fast_length / 2.0
        self._fast_initial_ts: TimePoint = TimePoint(initial_state.metadata.timestamp_us)
        self._fast_static_tuple = (
            self._fast_initial_ts,
            initial_state.metadata,
            initial_state.tracked_object_type,
        )
        self._fast_path_start: float = float(self._path.get_start_progress()) if self._path is not None else 0.0
        self._fast_path_end: float = float(self._path.get_end_progress()) if self._path is not None else 0.0

        # This variable is used to trigger when the _full_agent_state needs to be recalculated
        self._requires_state_update: bool = True
        self._fast_state_exact: Optional[bool] = None
        self._full_agent_state: Optional[Agent] = None
        self._fast_pose_x: float = float(initial_state.box._center.x)
        self._fast_pose_y: float = float(initial_state.box._center.y)
        self._fast_pose_h: float = float(initial_state.box._center.heading)

        # Transient fast-mode caches keyed by monotonic path version + progress bounds + exact_mode
        self._fast_path_version: int = 0
        self._fast_end_seg_out: Optional[Tuple[LaneGraphEdgeMapObject, Tuple[Tuple[LaneGraphEdgeMapObject, str, bool], ...]]] = None
        self._fast_proj_fp_key: Optional[Tuple[int, float, float, float, bool]] = None
        self._fast_proj_fp_val: Optional[Polygon] = None
        self._fast_proj_spec_key: Optional[Tuple[int, float, float, float, bool]] = None
        self._fast_proj_spec_val: Optional[Tuple[np.ndarray, float, OrientedBox, List[Optional[Polygon]]]] = None
        self._fast_path_xy_key: Optional[Tuple[int, float, bool]] = None
        self._fast_path_xy_val: Optional[np.ndarray] = None
        self._fast_path_buf_key: Optional[Tuple[int, float, bool]] = None
        self._fast_path_buf_val: Optional[Polygon] = None

    def propagate(self, lead_agent: IDMLeadAgentState, tspan: float) -> None:
        """
        Propagate agent forward according to the IDM policy.

        :param lead_agent: the agent leading this agent
        :param tspan: the interval of time to propagate for
        """
        speed_limit = self._route[-1].speed_limit_mps
        if speed_limit is not None and speed_limit > 0.0:
            self._policy._target_velocity = speed_limit

        can_fast_pol = is_fast_enabled() and is_stock_idm_policy(self._policy)
        if can_fast_pol:
            exact_mode = is_exact_math_mode()
            if exact_mode or (self._path is not None and self._path._fast_enabled):
                dp, nv = step_idm_policy_fast(
                    self._state.velocity,
                    lead_agent.progress,
                    lead_agent.velocity,
                    lead_agent.length_rear,
                    self._policy,
                    tspan,
                    exact_mode=exact_mode,
                )
                self._state.progress += dp
                self._state.velocity = nv
                self._requires_state_update = True
                return

        solution = self._policy.solve_forward_euler_idm_policy(
            IDMAgentState(0, self._state.velocity), lead_agent, tspan
        )
        self._state.progress += solution.progress
        self._state.velocity = max(solution.velocity, 0)

        # A caching flag to trigger re-computation of self.agent
        self._requires_state_update = True

    def _fast_propagate_scalar(
        self, lead_progress: float, lead_velocity: float, lead_length_rear: float, tspan: float
    ) -> None:
        """Scalar IDM propagation without allocating an ``IDMLeadAgentState``."""
        pol = self._policy
        if not is_stock_idm_policy(pol):
            self.propagate(
                IDMLeadAgentState(progress=lead_progress, velocity=lead_velocity, length_rear=lead_length_rear),
                tspan,
            )
            return
        speed_limit = self._route[-1].speed_limit_mps
        if speed_limit is not None and speed_limit > 0.0:
            pol._target_velocity = speed_limit
        dp, nv = step_idm_policy_fast(
            self._state.velocity, lead_progress, lead_velocity, lead_length_rear, pol, tspan
        )
        self._state.progress += dp
        self._state.velocity = nv
        self._requires_state_update = True

    def _fast_get_heading(self) -> float:
        """Return current agent heading without re-traversing ``to_se2()`` when state is fresh."""
        if not self._requires_state_update and self._fast_state_exact == is_exact_math_mode():
            return self._fast_pose_h
        p = self._state.progress
        lo = self._fast_path_start
        hi = self._fast_path_end
        bp = lo if not (p > lo) else (hi if p > hi else p)
        return self._get_agent_at_progress(bp)._box._center.heading

    @property
    def agent(self) -> Agent:
        """:return: the agent as a Agent object"""
        return self._get_agent_at_progress(self._get_bounded_progress())

    @property
    def polygon(self) -> Polygon:
        """:return: the agent as a Agent object"""
        return self.agent.box.geometry

    def get_route(self) -> List[LaneGraphEdgeMapObject]:
        """:return: The route the IDM agent is following."""
        return list(self._route)

    @property
    def projected_footprint(self) -> Polygon:
        """
        Returns the agent's projected footprint along it's planned path. The extended length is proportional
        to it's current velocity
        :return: The agent's projected footprint as a Polygon.
        """
        start_progress = self._clamp_progress(self.progress - self.length / 2)
        end_progress = self._clamp_progress(self.progress + self.length / 2 + self.velocity * self._policy.headway_time)
        if is_fast_enabled() and self._path._fast_enabled:
            bounded_progress = self._get_bounded_progress()
            cache_key = (self._fast_path_version, start_progress, end_progress, bounded_progress, is_exact_math_mode())
            if self._fast_proj_fp_key == cache_key and self._fast_proj_fp_val is not None:
                _ = self._get_agent_at_progress(bounded_progress)
                return self._fast_proj_fp_val
            poly = fast_union_pair(
                fast_flat_buffer_linestring(self._path._fast_trim_xy(start_progress, end_progress), self.width / 2),
                self.polygon,
            )
            self._fast_proj_fp_key = cache_key
            self._fast_proj_fp_val = poly
            return poly
        projected_path = path_to_linestring(trim_path(self._path, start_progress, end_progress))
        return unary_union([projected_path.buffer((self.width / 2), cap_style=CAP_STYLE.flat), self.polygon])

    def _fast_get_path_to_go_xy(self) -> np.ndarray:
        """Cached contiguous float64[K, 2] coordinates of ``get_path_to_go()``."""
        p = self._state.progress
        lo = self._fast_path_start
        hi = self._fast_path_end
        bounded_progress = lo if not (p > lo) else (hi if p > hi else p)
        cache_key = (self._fast_path_version, bounded_progress, is_exact_math_mode())
        if self._fast_path_xy_key == cache_key and self._fast_path_xy_val is not None:
            return self._fast_path_xy_val
        pts = self._path._fast_trim_up_to_xy(bounded_progress)
        self._fast_path_xy_key = cache_key
        self._fast_path_xy_val = pts
        return pts

    def _fast_get_projected_footprint_spec(
        self,
        cpp_mod: Optional[object] = None,
    ) -> Tuple[np.ndarray, float, OrientedBox, List[Optional[Polygon]]]:
        """Immutable lazy descriptor for ``projected_footprint`` (zero Shapely calls until materialized)."""
        p = self._state.progress
        v = self._state.velocity
        hl = self._fast_half_l
        lo = self._fast_path_start
        hi = self._fast_path_end
        sp_raw = p - hl
        start_progress = lo if not (sp_raw > lo) else (hi if sp_raw > hi else sp_raw)
        ep_raw = p + hl + v * self._policy._headway_time
        end_progress = lo if not (ep_raw > lo) else (hi if ep_raw > hi else ep_raw)
        bounded_progress = lo if not (p > lo) else (hi if p > hi else p)
        exact_mode = is_exact_math_mode()
        cache_key = (self._fast_path_version, start_progress, end_progress, bounded_progress, exact_mode)
        if self._fast_proj_spec_key == cache_key and self._fast_proj_spec_val is not None:
            _ = self._get_agent_at_progress(bounded_progress)
            return self._fast_proj_spec_val
        trim_c = getattr(cpp_mod, "path_trim_xy_c", None) if cpp_mod is not None else None
        if trim_c is not None:
            pts_xy = trim_c(
                self._path._progress_arr, self._path._xy_arr, start_progress, end_progress, _alloc_k2_f64, exact_mode
            )
        else:
            pts_xy = self._path._fast_trim_xy(start_progress, end_progress)
        half_w = self._fast_half_w
        box = self._get_agent_at_progress(bounded_progress)._box
        cached_poly = self._fast_proj_fp_val if self._fast_proj_fp_key == cache_key else None
        holder: List[Optional[Polygon]] = [cached_poly]
        spec = (pts_xy, half_w, box, holder)
        self._fast_proj_spec_key = cache_key
        self._fast_proj_spec_val = spec
        return spec

    def _fast_get_path_to_go_buffer(self) -> Polygon:
        """Cached buffered LineString of ``get_path_to_go()`` for IDMAgentManager intersection queries."""
        bounded_progress = self._get_bounded_progress()
        cache_key = (self._fast_path_version, bounded_progress, is_exact_math_mode())
        if self._fast_path_buf_key == cache_key and self._fast_path_buf_val is not None:
            return self._fast_path_buf_val
        if self._path._fast_enabled:
            buf = fast_flat_buffer_linestring(self._fast_get_path_to_go_xy(), self.width / 2)
        else:
            agent_path = path_to_linestring(self.get_path_to_go())
            buf = agent_path.buffer((self.width / 2), cap_style=CAP_STYLE.flat)
        self._fast_path_buf_key = cache_key
        self._fast_path_buf_val = buf
        return buf

    @property
    def width(self) -> float:
        """:return: [m] agent's width"""
        return float(self._initial_state.box.width)

    @property
    def length(self) -> float:
        """:return: [m] agent's length"""
        return float(self._initial_state.box.length)

    @property
    def progress(self) -> float:
        """:return: [m] agent's progress"""
        return self._state.progress  # type: ignore

    @property
    def velocity(self) -> float:
        """:return: [m/s] agent's velocity along the path"""
        return self._state.velocity  # type: ignore

    @property
    def end_segment(self) -> LaneGraphEdgeMapObject:
        """
        Returns the last segment in the agent's route
        :return: End segment as a LaneGraphEdgeMapObject
        """
        return self._route[-1]

    def to_se2(self) -> StateSE2:
        """
        :return: the agent as a StateSE2 object
        """
        return self._get_agent_at_progress(self._get_bounded_progress()).box.center

    def is_active(self, iteration: int) -> bool:
        """
        Return if the agent should be active at a simulation iteration

        :param iteration: the current simulation iteration
        :return: true if active, false otherwise
        """
        return self._start_iteration <= iteration

    def has_valid_path(self) -> bool:
        """
        :return: true if agent has a valid path, false otherwise
        """
        return self._path is not None

    def _get_bounded_progress(self) -> float:
        """
        :return: [m] The agent's progress. The progress is clamped between the start and end progress of it's path
        """
        return self._clamp_progress(self._state.progress)

    def get_path_to_go(self) -> List[ProgressStateSE2]:
        """
        :return: The agent's path trimmed to start at the agent's current progress
        """
        return trim_path_up_to_progress(self._path, self._get_bounded_progress())  # type: ignore

    def get_progress_to_go(self) -> float:
        """
        return: [m] the progress left until the end of the path
        """
        return self._path.get_end_progress() - self.progress  # type: ignore

    def get_agent_with_planned_trajectory(self, num_samples: int, sampling_time: float) -> Agent:
        """
        Samples the the agent's trajectory. The velocity is assumed to be constant over the sampled trajectory
        :param num_samples: number of elements to sample.
        :param sampling_time: [s] time interval of sequence to sample from.
        :return: the agent's trajectory as a list of Agent
        """
        return self._get_agent_at_progress(self._get_bounded_progress(), num_samples, sampling_time)

    def plan_route(
        self,
        traffic_light_status: Dict[TrafficLightStatusType, List[str]],
        green_lc_set: Optional[Set[str]] = None,
        red_lc_set: Optional[Set[str]] = None,
    ) -> None:
        """
        The planning logic for the agent.
            - Prefers going straight. Selects edge with the lowest curvature.
            - Looks to add a segment to the route if:
                - the progress to go is less than the agent's desired velocity multiplied by the desired headway time
                  plus the minimum path length
                - the outgoing segment is active

        :param traffic_light_status: {traffic_light_status: lane_connector_ids} A dictionary containing traffic light information
        """
        if (
            self._path is not None
            and self._path._fast_enabled
            and (self._fast_path_end - self._state.progress)
            >= self._minimum_path_length + self._policy._target_velocity * self._policy._headway_time
        ):
            return
        green_lookup = green_lc_set
        red_lookup = red_lc_set
        fast_mode = is_fast_enabled()
        while (
            self.get_progress_to_go()
            < self._minimum_path_length + self._policy.target_velocity * self._policy.headway_time
        ):
            selected_outgoing_edges = []
            if fast_mode:
                end_seg = self._route[-1]
                cached_out = getattr(self, "_fast_end_seg_out", None)
                if cached_out is not None and cached_out[0] is end_seg:
                    out_meta = cached_out[1]
                else:
                    out_meta = tuple((e, e.id, e.has_traffic_lights()) for e in end_seg.outgoing_edges)
                    self._fast_end_seg_out = (end_seg, out_meta)
                if not out_meta:
                    break
                for edge, edge_id, has_tl in out_meta:
                    if has_tl:
                        if green_lookup is None:
                            green_lookup = traffic_light_status[TrafficLightStatusType.GREEN]
                        if edge_id in green_lookup:
                            selected_outgoing_edges.append(edge)
                    else:
                        if red_lookup is None:
                            red_lookup = traffic_light_status[TrafficLightStatusType.RED]
                        if edge_id not in red_lookup:
                            selected_outgoing_edges.append(edge)
            else:
                outgoing_edges = self.end_segment.outgoing_edges
                if not outgoing_edges:
                    break

                for edge in outgoing_edges:
                    # Intersection handling
                    if edge.has_traffic_lights():
                        if green_lookup is None:
                            green_lookup = traffic_light_status[TrafficLightStatusType.GREEN]
                        if edge.id in green_lookup:
                            selected_outgoing_edges.append(edge)
                    # Normal road
                    else:
                        if red_lookup is None:
                            red_lookup = traffic_light_status[TrafficLightStatusType.RED]
                        if edge.id not in red_lookup:
                            selected_outgoing_edges.append(edge)

            if not selected_outgoing_edges:
                break
            # Select edge with the lowest curvature (prefer going straight)
            curvatures = [abs(edge.baseline_path.get_curvature_at_arc_length(0.0)) for edge in selected_outgoing_edges]
            idx = np.argmin(curvatures)
            new_segment = selected_outgoing_edges[idx]

            self._route.append(new_segment)
            self._path = create_path_from_se2(self.get_path_to_go() + new_segment.baseline_path.discrete_path)
            self._state.progress = 0
            self._fast_path_start = float(self._path.get_start_progress())
            self._fast_path_end = float(self._path.get_end_progress())
            self._fast_path_version += 1
            self._fast_proj_fp_key = None
            self._fast_proj_fp_val = None
            self._fast_proj_spec_key = None
            self._fast_proj_spec_val = None
            self._fast_path_xy_key = None
            self._fast_path_xy_val = None
            self._fast_path_buf_key = None
            self._fast_path_buf_val = None

    def _get_agent_at_progress(
        self, progress: float, num_samples: Optional[int] = None, sampling_time: Optional[float] = None
    ) -> Agent:
        """
        Returns the agent as a box at a given progress
        :param progress: the arc length along the agent's path
        :return: the agent as a Agent object at the given progress
        """
        # Caching
        exact_mode = is_exact_math_mode()
        fast_mode = is_fast_enabled()
        has_pred = bool(num_samples and sampling_time)
        pred_key = (int(num_samples), float(sampling_time)) if has_pred else None
        if (
            not self._requires_state_update
            and self._full_agent_state is not None
            and self._fast_state_exact == exact_mode
            and (
                (not has_pred and (self._path is None or not self._full_agent_state._predictions))
                or (
                    has_pred
                    and (
                        (not exact_mode and not self._full_agent_state._predictions)
                        or (
                            bool(self._full_agent_state._predictions)
                            and getattr(self, "_fast_state_pred_key", None) == pred_key
                        )
                    )
                )
            )
            and (fast_mode or self._full_agent_state._velocity._array is not None)
        ):
            return self._full_agent_state

        if self._path is not None:
            if fast_mode and not has_pred and self._path._fast_enabled:
                ag = fast_build_idm_agent_state(self, progress, exact_mode)
                self._fast_state_pred_key = None
                return ag

            init_pose = self._path.get_state_at_progress(progress)
            box = OrientedBox.from_new_pose(
                self._initial_state.box, StateSE2(init_pose.x, init_pose.y, init_pose.heading)
            )
            future_trajectory = None

            if has_pred:
                progress_samples = [
                    self._clamp_progress(progress + self.velocity * sampling_time * (step + 1))
                    for step in range(num_samples)
                ]
                future_poses = self._path.get_state_at_progresses(progress_samples)
                time_stamps = [TimePoint(int(1e6 * sampling_time * (step + 1))) for step in range(num_samples)]
                init_way_point = [Waypoint(TimePoint(0), box, self._velocity_to_global_frame(init_pose.heading))]
                waypoints = [
                    Waypoint(
                        time,
                        OrientedBox.from_new_pose(self._initial_state.box, pose),
                        self._velocity_to_global_frame(pose.heading),
                    )
                    for time, pose in zip(time_stamps, future_poses)
                ]
                future_trajectory = PredictedTrajectory(1.0, init_way_point + waypoints)

            self._full_agent_state = Agent(
                metadata=self._initial_state.metadata,
                oriented_box=box,
                velocity=self._velocity_to_global_frame(init_pose.heading),
                tracked_object_type=self._initial_state.tracked_object_type,
                predictions=[future_trajectory] if future_trajectory is not None else [],
            )
            self._fast_pose_x = init_pose.x
            self._fast_pose_y = init_pose.y
            self._fast_pose_h = init_pose.heading

        else:
            self._full_agent_state = Agent(
                metadata=self._initial_state.metadata,
                oriented_box=self._initial_state.box,
                velocity=self._initial_state.velocity,
                tracked_object_type=self._initial_state.tracked_object_type,
                predictions=self._initial_state.predictions,
            )
            self._fast_pose_x = self._initial_state.box._center.x
            self._fast_pose_y = self._initial_state.box._center.y
            self._fast_pose_h = self._initial_state.box._center.heading
        self._requires_state_update = False
        self._fast_state_exact = exact_mode
        self._fast_state_pred_key = pred_key
        return self._full_agent_state

    def _clamp_progress(self, progress: float) -> float:
        """
        Clamp the progress to be between the agent's path bounds
        :param progress: [m] the progress along the agent's path
        :return: [m] the progress clamped between the start and end progress of the agent's path
        """
        if self._path._fast_enabled:
            lo = self._fast_path_start
            hi = self._fast_path_end
            return lo if not (progress > lo) else (hi if progress > hi else progress)
        return max(self._path.get_start_progress(), (min(progress, self._path.get_end_progress())))  # type: ignore

    def _convert_route_to_path(self) -> InterpolatedPath:
        """
        Converts the route into an InterpolatedPath
        :return: InterpolatedPath from the agent's route
        """
        blp: List[StateSE2] = []
        for segment in self._route:
            blp.extend(segment.baseline_path.discrete_path)
        return create_path_from_se2(blp)

    def _velocity_to_global_frame(self, heading: float) -> StateVector2D:
        """
        Transform agent's velocity along the path to global frame
        :param heading: [rad] The heading defining the transform to global frame.
        :return: The velocity vector in global frame.
        """
        if is_fast_enabled():
            v = self.velocity
            return StateVector2D(v * math.cos(heading), v * math.sin(heading))
        return StateVector2D(self.velocity * np.cos(heading), self.velocity * np.sin(heading))
