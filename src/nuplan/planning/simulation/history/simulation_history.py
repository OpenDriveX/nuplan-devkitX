from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from nuplan._fast.config import is_fast_enabled
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.maps_datatypes import TrafficLightStatusData
from nuplan.planning.simulation.observation.observation_type import Observation
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory


@dataclass(frozen=True)
class SimulationHistorySample:
    """
    Single SimulationHistory sample point.
    """

    iteration: SimulationIteration  # The simulation iteration the sample was appended
    ego_state: EgoState  # The ego state
    trajectory: AbstractTrajectory  # The ego planned trajectory
    observation: Observation  # The observations (vehicles, pedestrians, cyclists)
    traffic_light_status: List[TrafficLightStatusData]  # Traffic light status


class SimulationHistory:
    """
    Simulation history including a sequence of simulation states.
    """

    def __init__(
        self,
        map_api: Union[AbstractMap, Callable[[], AbstractMap]],
        mission_goal: Union[Optional[StateSE2], Callable[[], Optional[StateSE2]]],
        data: Optional[List[SimulationHistorySample]] = None,
    ) -> None:
        """
        Construct the history
        :param map_api: abstract map api (or lazy callable provider) for accessing the maps
        :param mission_goal: mission goal (or lazy callable provider) for which this history was recorded for
        :param data: A list of simulation data.
        """
        if callable(map_api):
            self._map_api_val: Optional[AbstractMap] = None
            self._map_api_provider: Optional[Callable[[], AbstractMap]] = map_api
        else:
            self._map_api_val = map_api
            self._map_api_provider = None

        if callable(mission_goal):
            self._mission_goal_val: Optional[StateSE2] = None
            self._mission_goal_provider: Optional[Callable[[], Optional[StateSE2]]] = mission_goal
        else:
            self._mission_goal_val = mission_goal
            self._mission_goal_provider = None

        self.data: List[SimulationHistorySample] = data if data is not None else list()
        self._fast_cache_sig: Optional[Tuple[int, int, int]] = None
        self._fast_ego_states_cache: Optional[List[EgoState]] = None
        self._fast_derived_cache: Dict[Any, Any] = {}

    @property
    def map_api(self) -> AbstractMap:
        val = self._map_api_val
        if val is None and self._map_api_provider is not None:
            val = self._map_api_provider()
            self._map_api_val = val
            self._map_api_provider = None
        return val  # type: ignore[return-value]

    @map_api.setter
    def map_api(self, value: AbstractMap) -> None:
        self._map_api_val = value
        self._map_api_provider = None

    @property
    def mission_goal(self) -> Optional[StateSE2]:
        if self._mission_goal_provider is not None:
            self._mission_goal_val = self._mission_goal_provider()
            self._mission_goal_provider = None
        return self._mission_goal_val

    @mission_goal.setter
    def mission_goal(self, value: Optional[StateSE2]) -> None:
        self._mission_goal_val = value
        self._mission_goal_provider = None

    def __getstate__(self) -> Dict[str, Any]:
        # Materialize lazy fields only if pickling standalone SimulationHistory;
        # note Simulation.__reduce__ does not pickle _history directly.
        _ = self.map_api
        _ = self.mission_goal
        state = self.__dict__.copy()
        state.pop("_fast_cache_sig", None)
        state.pop("_fast_ego_states_cache", None)
        state.pop("_fast_derived_cache", None)
        return state

    def _get_fast_cache(self) -> Dict[Any, Any]:
        data = self.data
        sig = (len(data), id(data[0]), id(data[-1])) if data else (0, 0, 0)
        if getattr(self, "_fast_cache_sig", None) != sig:
            self._fast_cache_sig = sig
            self._fast_ego_states_cache = None
            cache: Dict[Any, Any] = {}
            self._fast_derived_cache = cache
            return cache
        return self._fast_derived_cache

    def _get_fast_ego_states_ro(self) -> List[EgoState]:
        self._get_fast_cache()
        cached = self._fast_ego_states_cache
        if cached is None:
            cached = [sample.ego_state for sample in self.data]
            self._fast_ego_states_cache = cached
        return cached

    def add_sample(self, sample: SimulationHistorySample) -> None:
        """
        Add a sample to history
        :param sample: one snapshot of a simulation
        """
        self.data.append(sample)
        self._fast_cache_sig = None

    def last(self) -> SimulationHistorySample:
        """
        :return: last sample from history, or raise if empty
        """
        if not self.data:
            raise RuntimeError("Data is empty!")
        return self.data[-1]

    def reset(self) -> None:
        """
        Clear the stored data
        """
        self.data.clear()
        self._fast_cache_sig = None

    def __len__(self) -> int:
        """
        Return the number of history samples as len().
        """
        return len(self.data)

    @property
    def extract_ego_state(self) -> List[EgoState]:
        """
        Extract ego states in simulation history.
        :return An List of ego_states.
        """
        if is_fast_enabled():
            return list(self._get_fast_ego_states_ro())
        return [sample.ego_state for sample in self.data]

    @property
    def interval_seconds(self) -> float:
        """
        Return the interval between SimulationHistorySamples.
        :return The interval in seconds.
        """
        if not self.data or len(self.data) < 1:
            raise ValueError("Data is empty!")
        elif len(self.data) < 2:
            raise ValueError("Can't calculate the interval of a single-iteration simulation.")

        return float(self.data[1].iteration.time_s - self.data[0].iteration.time_s)  # float cast is for mypy
