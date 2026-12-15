from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Type

from nuplan._fast.config import is_fast_enabled
from nuplan.common.actor_state.tracked_objects import TrackedObject
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.common.utils.helpers import get_unique_incremental_track_id
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.abstract_observation import AbstractObservation
from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
from nuplan.planning.simulation.observation.idm.idm_agents_builder import build_idm_agents_on_map_rails
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration


class IDMAgents(AbstractObservation):
    """
    Simulate agents based on IDM policy.
    """

    def __init__(
        self,
        target_velocity: float,
        min_gap_to_lead_agent: float,
        headway_time: float,
        accel_max: float,
        decel_max: float,
        open_loop_detections_types: List[str],
        scenario: AbstractScenario,
        minimum_path_length: float = 20,
        planned_trajectory_samples: Optional[int] = None,
        planned_trajectory_sample_interval: Optional[float] = None,
        radius: float = 100,
    ):
        """
        Constructor for IDMAgents

        :param target_velocity: [m/s] Desired velocity in free traffic
        :param min_gap_to_lead_agent: [m] Minimum relative distance to lead vehicle
        :param headway_time: [s] Desired time headway. The minimum possible time to the vehicle in front
        :param accel_max: [m/s^2] maximum acceleration
        :param decel_max: [m/s^2] maximum deceleration (positive value)
        :param scenario: scenario
        :param open_loop_detections_types: The open-loop detection types to include.
        :param minimum_path_length: [m] The minimum path length to maintain.
        :param planned_trajectory_samples: number of elements to sample for the planned trajectory.
        :param planned_trajectory_sample_interval: [s] time interval of sequence to sample from.
        :param radius: [m] Only agents within this radius around the ego will be simulated.
        """
        self.current_iteration = 0

        self._target_velocity = target_velocity
        self._min_gap_to_lead_agent = min_gap_to_lead_agent
        self._headway_time = headway_time
        self._accel_max = accel_max
        self._decel_max = decel_max
        self._scenario = scenario
        self._open_loop_detections_types: List[TrackedObjectType] = []
        self._minimum_path_length = minimum_path_length
        self._planned_trajectory_samples = planned_trajectory_samples
        self._planned_trajectory_sample_interval = planned_trajectory_sample_interval
        self._radius = radius

        # Prepare IDM agent manager
        self._idm_agent_manager: Optional[IDMAgentManager] = None
        self._initialize_open_loop_detection_types(open_loop_detections_types)
        self._fast_open_loop_cache_iter: int = -1
        self._fast_open_loop_cache_tracks: Optional[List[TrackedObject]] = None
        self._fast_open_loop_cache_tid_state: Optional[Tuple[int, int, int]] = None

    def reset(self) -> None:
        """Inherited, see superclass."""
        self.current_iteration = 0
        self._idm_agent_manager = None
        self._fast_open_loop_cache_iter = -1
        self._fast_open_loop_cache_tracks = None
        self._fast_open_loop_cache_tid_state = None

    def _initialize_open_loop_detection_types(self, open_loop_detections: List[str]) -> None:
        """
        Initializes open-loop detections with the enum types from TrackedObjectType
        :param open_loop_detections: A list of open-loop detections types as strings
        :return: A list of open-loop detections types as strings as the corresponding TrackedObjectType
        """
        for _type in open_loop_detections:
            try:
                self._open_loop_detections_types.append(TrackedObjectType[_type])
            except KeyError:
                raise ValueError(f"The given detection type {_type} does not exist or is not supported!")

    def _get_idm_agent_manager(self) -> IDMAgentManager:
        """
        Create idm agent manager in case it does not already exists
        :return: IDMAgentManager
        """
        if not self._idm_agent_manager:
            agents, agent_occupancy = build_idm_agents_on_map_rails(
                self._target_velocity,
                self._min_gap_to_lead_agent,
                self._headway_time,
                self._accel_max,
                self._decel_max,
                self._minimum_path_length,
                self._scenario,
                self._open_loop_detections_types,
            )
            self._idm_agent_manager = IDMAgentManager(agents, agent_occupancy, self._scenario.map_api)

        return self._idm_agent_manager

    def observation_type(self) -> Type[Observation]:
        """Inherited, see superclass."""
        return DetectionsTracks  # type: ignore

    def initialize(self) -> None:
        """Inherited, see superclass."""
        pass

    def get_observation(self) -> DetectionsTracks:
        """Inherited, see superclass."""
        detections = self._get_idm_agent_manager().get_active_agents(
            self.current_iteration, self._planned_trajectory_samples, self._planned_trajectory_sample_interval
        )
        if self._open_loop_detections_types:
            open_loop_detections = self._get_open_loop_track_objects(self.current_iteration)
            detections.tracked_objects.tracked_objects.extend(open_loop_detections)
        return detections

    def update_observation(
        self, iteration: SimulationIteration, next_iteration: SimulationIteration, history: SimulationHistoryBuffer
    ) -> None:
        """Inherited, see superclass."""
        self.current_iteration = next_iteration.index
        tspan = next_iteration.time_s - iteration.time_s
        traffic_light_data = self._scenario.get_traffic_light_status_at_iteration(self.current_iteration)

        # Extract traffic light data into Dict[traffic_light_status, lane_connector_ids]
        traffic_light_status: Dict[TrafficLightStatusType, List[str]] = defaultdict(list)

        for data in traffic_light_data:
            traffic_light_status[data.status].append(str(data.lane_connector_id))

        ego_state, _ = history.current_state
        self._get_idm_agent_manager().propagate_agents(
            ego_state,
            tspan,
            self.current_iteration,
            traffic_light_status,
            self._get_open_loop_track_objects(self.current_iteration),
            self._radius,
        )

    def _get_open_loop_track_objects(self, iteration: int) -> List[TrackedObject]:
        """
        Get open-loop tracked objects from scenario.
        :param iteration: The simulation iteration.
        :return: A list of TrackedObjects.
        """
        if is_fast_enabled():
            clear_epoch = getattr(get_unique_incremental_track_id, "_clear_epoch", None)
            if self._fast_open_loop_cache_iter == iteration and self._fast_open_loop_cache_tracks is not None:
                cached_tracks = self._fast_open_loop_cache_tracks
                saved_state = self._fast_open_loop_cache_tid_state
                if clear_epoch is not None:
                    if saved_state is not None and saved_state[0] == clear_epoch:
                        return cached_tracks
                else:
                    ci = get_unique_incremental_track_id.cache_info()
                    tid_id = int(getattr(get_unique_incremental_track_id, "id", -1))
                    cur_state = (tid_id - ci.misses, ci.currsize, ci.misses)
                    if (
                        saved_state is not None
                        and cur_state[0] == saved_state[0]
                        and cur_state[1] >= saved_state[1]
                        and cur_state[2] >= saved_state[2]
                        and all(
                            t.metadata.track_id == get_unique_incremental_track_id(t.metadata.track_token)
                            for t in cached_tracks
                        )
                    ):
                        return cached_tracks
                self._fast_open_loop_cache_iter = -1
                self._fast_open_loop_cache_tracks = None
                self._fast_open_loop_cache_tid_state = None
            fast_filtered = getattr(self._scenario, "_fast_get_tracked_objects_of_types_at_iteration", None)
            if fast_filtered is not None:
                tracks = fast_filtered(iteration, self._open_loop_detections_types)
            else:
                detections = self._scenario.get_tracked_objects_at_iteration(iteration)
                tracks = detections.tracked_objects.get_tracked_objects_of_types(
                    self._open_loop_detections_types
                )  # type: ignore
            self._fast_open_loop_cache_iter = iteration
            self._fast_open_loop_cache_tracks = tracks
            clear_epoch_after = getattr(get_unique_incremental_track_id, "_clear_epoch", None)
            if clear_epoch_after is not None:
                self._fast_open_loop_cache_tid_state = (int(clear_epoch_after), 0, 0)
            else:
                ci_after = get_unique_incremental_track_id.cache_info()
                tid_after = int(getattr(get_unique_incremental_track_id, "id", -1))
                self._fast_open_loop_cache_tid_state = (tid_after - ci_after.misses, ci_after.currsize, ci_after.misses)
            return tracks
        detections = self._scenario.get_tracked_objects_at_iteration(iteration)
        return detections.tracked_objects.get_tracked_objects_of_types(self._open_loop_detections_types)  # type: ignore
