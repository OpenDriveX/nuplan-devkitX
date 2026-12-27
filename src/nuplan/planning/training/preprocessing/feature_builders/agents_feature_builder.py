from typing import Dict, List, Optional, Tuple, Type, cast

import torch

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.scenario_builder.scenario_utils import sample_indices_with_time_horizon
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractModelFeature
from nuplan.planning.training.preprocessing.feature_builders.scriptable_feature_builder import ScriptableFeatureBuilder
from nuplan.planning.training.preprocessing.features.agents import Agents
from nuplan.planning.training.preprocessing.utils.agents_preprocessing import (
    build_ego_features_from_tensor,
    compute_yaw_rate_from_state_tensors,
    convert_absolute_quantities_to_relative,
    filter_agents_tensor,
    pack_agents_tensor,
    pad_agent_states,
    sampled_past_ego_states_to_tensor,
    sampled_past_timestamps_to_tensor,
    sampled_tracked_objects_to_tensor_list,
)


def _extract_scenario_agent_inputs(
    scenario: AbstractScenario, num_past_poses: int, past_time_horizon: float
) -> Tuple[List[EgoState], List[TimePoint], List[TrackedObjects]]:
    sampled_past_ego_states = list(
        scenario.get_ego_past_trajectory(iteration=0, num_samples=num_past_poses, time_horizon=past_time_horizon)
    ) + [scenario.initial_ego_state]
    time_stamps = list(
        scenario.get_past_timestamps(iteration=0, num_samples=num_past_poses, time_horizon=past_time_horizon)
    ) + [scenario.start_time]
    sampled_past_observations = [
        tracked_objects.tracked_objects
        for tracked_objects in scenario.get_past_tracked_objects(
            iteration=0, time_horizon=past_time_horizon, num_samples=num_past_poses
        )
    ] + [scenario.initial_tracked_objects.tracked_objects]
    assert len(sampled_past_ego_states) == len(sampled_past_observations), (
        "Expected the trajectory length of ego and agent to be equal. "
        f"Got ego: {len(sampled_past_ego_states)} and agent: {len(sampled_past_observations)}"
    )
    assert len(sampled_past_observations) > 2, (
        f"Trajectory of length of {len(sampled_past_observations)} needs to be at least 3"
    )
    return sampled_past_ego_states, time_stamps, sampled_past_observations


def _extract_simulation_agent_inputs(
    current_input: PlannerInput, num_past_poses: int, past_time_horizon: float
) -> Tuple[List[EgoState], List[TimePoint], List[TrackedObjects]]:
    history = current_input.history
    assert isinstance(
        history.observations[0], DetectionsTracks
    ), f"Expected observation of type DetectionTracks, got {type(history.observations[0])}"
    present_ego_state, present_observation = history.current_state
    past_observations = history.observations[:-1]
    past_ego_states = history.ego_states[:-1]
    assert history.sample_interval, "SimulationHistoryBuffer sample interval is None"
    indices = sample_indices_with_time_horizon(num_past_poses, past_time_horizon, history.sample_interval)
    try:
        sampled_past_observations = [
            cast(DetectionsTracks, past_observations[-idx]).tracked_objects for idx in reversed(indices)
        ]
        sampled_past_ego_states = [past_ego_states[-idx] for idx in reversed(indices)]
    except IndexError:
        raise RuntimeError(
            f"SimulationHistoryBuffer duration: {history.duration} is "
            f"too short for requested past_time_horizon: {past_time_horizon}. "
            f"Please increase the simulation_buffer_duration in default_simulation.yaml"
        )
    sampled_past_observations.append(cast(DetectionsTracks, present_observation).tracked_objects)
    sampled_past_ego_states.append(present_ego_state)
    return sampled_past_ego_states, [state.time_point for state in sampled_past_ego_states], sampled_past_observations


def _build_agents_tensor_from_raw(
    agents: List[torch.Tensor],
    anchor_ego_state: torch.Tensor,
    time_stamps: torch.Tensor,
    agents_states_dim: int,
) -> torch.Tensor:
    agent_history = filter_agents_tensor(agents, reverse=True)
    if agent_history[-1].shape[0] == 0:
        return torch.zeros((len(agent_history), 0, agents_states_dim)).float()
    padded_agent_states = pad_agent_states(agent_history, reverse=True)
    local_coords_agent_states = convert_absolute_quantities_to_relative(padded_agent_states, anchor_ego_state)
    yaw_rate_horizon = compute_yaw_rate_from_state_tensors(padded_agent_states, time_stamps)
    return pack_agents_tensor(local_coords_agent_states, yaw_rate_horizon)


def _base_precomputed_feature_config(
    num_past_poses: int, past_time_horizon: float, extra_tracked_fields: Optional[Dict[str, str]] = None
) -> Dict[str, Dict[str, str]]:
    base = {"iteration": "0", "num_samples": str(num_past_poses), "time_horizon": str(past_time_horizon)}
    tracked = {**base, **(extra_tracked_fields or {})}
    return {
        "past_ego_states": dict(base),
        "past_time_stamps": dict(base),
        "past_tracked_objects": tracked,
    }


class AgentsFeatureBuilder(ScriptableFeatureBuilder):
    """Builder for constructing agent features during training and simulation."""

    def __init__(
        self, trajectory_sampling: TrajectorySampling, object_type: TrackedObjectType = TrackedObjectType.VEHICLE
    ) -> None:
        """
        Initializes AgentsFeatureBuilder.
        :param trajectory_sampling: Parameters of the sampled trajectory of every agent
        :param object_type: Type of agents (TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN) set to TrackedObjectType.VEHICLE by default
        """
        super().__init__()
        if object_type not in [TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN]:
            raise ValueError(
                f"The model's been tested just for vehicles and pedestrians types, but the provided object_type is {object_type}."
            )
        self.num_past_poses = trajectory_sampling.num_poses
        self.past_time_horizon = trajectory_sampling.time_horizon
        self.object_type = object_type
        self._agents_states_dim = Agents.agents_states_dim()

    @torch.jit.unused
    @classmethod
    def get_feature_unique_name(cls) -> str:
        """Inherited, see superclass."""
        return "agents"

    @torch.jit.unused
    @classmethod
    def get_feature_type(cls) -> Type[AbstractModelFeature]:
        """Inherited, see superclass."""
        return Agents  # type: ignore

    @torch.jit.unused
    def get_features_from_scenario(self, scenario: AbstractScenario) -> Agents:
        """Inherited, see superclass."""
        if type(self) is AgentsFeatureBuilder:
            from nuplan._fast.feature_builders import fast_build_agents_from_scenario

            fast = fast_build_agents_from_scenario(self, scenario, generic_mode=False)
            if fast is not None:
                return cast(Agents, fast)
        # Retrieve present/past ego states and agent boxes
        with torch.no_grad():
            sampled_past_ego_states, time_stamps, sampled_past_observations = _extract_scenario_agent_inputs(
                scenario, self.num_past_poses, self.past_time_horizon
            )
            tensors, list_tensors, list_list_tensors = self._pack_to_feature_tensor_dict(
                sampled_past_ego_states, time_stamps, sampled_past_observations
            )
            tensors, list_tensors, list_list_tensors = self.scriptable_forward(tensors, list_tensors, list_list_tensors)
            return self._unpack_feature_from_tensor_dict(tensors, list_tensors, list_list_tensors)

    @torch.jit.unused
    def get_features_from_simulation(
        self, current_input: PlannerInput, initialization: PlannerInitialization
    ) -> Agents:
        """Inherited, see superclass."""
        if type(self) is AgentsFeatureBuilder:
            from nuplan._fast.feature_builders import fast_build_agents_from_simulation

            fast = fast_build_agents_from_simulation(self, current_input, generic_mode=False)
            if fast is not None:
                return cast(Agents, fast)
        with torch.no_grad():
            sampled_past_ego_states, time_stamps, sampled_past_observations = _extract_simulation_agent_inputs(
                current_input, self.num_past_poses, self.past_time_horizon
            )
            tensors, list_tensors, list_list_tensors = self._pack_to_feature_tensor_dict(
                sampled_past_ego_states, time_stamps, sampled_past_observations
            )
            tensors, list_tensors, list_list_tensors = self.scriptable_forward(tensors, list_tensors, list_list_tensors)
            return self._unpack_feature_from_tensor_dict(tensors, list_tensors, list_list_tensors)

    @torch.jit.unused
    def _pack_to_feature_tensor_dict(
        self,
        past_ego_states: List[EgoState],
        past_time_stamps: List[TimePoint],
        past_tracked_objects: List[TrackedObjects],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[torch.Tensor]], Dict[str, List[List[torch.Tensor]]]]:
        """
        Packs the provided objects into tensors to be used with the scriptable core of the builder.
        :param past_ego_states: The past states of the ego vehicle.
        :param past_time_stamps: The past time stamps of the input data.
        :param past_tracked_objects: The past tracked objects.
        :return: The packed tensors.
        """
        past_ego_states_tensor = sampled_past_ego_states_to_tensor(past_ego_states)
        past_time_stamps_tensor = sampled_past_timestamps_to_tensor(past_time_stamps)
        past_tracked_objects_tensor_list = sampled_tracked_objects_to_tensor_list(
            past_tracked_objects=past_tracked_objects, object_type=self.object_type
        )

        return (
            {
                "past_ego_states": past_ego_states_tensor,
                "past_time_stamps": past_time_stamps_tensor,
            },
            {"past_tracked_objects": past_tracked_objects_tensor_list},
            {},
        )

    @torch.jit.unused
    def _unpack_feature_from_tensor_dict(
        self,
        tensor_data: Dict[str, torch.Tensor],
        list_tensor_data: Dict[str, List[torch.Tensor]],
        list_list_tensor_data: Dict[str, List[List[torch.Tensor]]],
    ) -> Agents:
        """
        Unpacks the data returned from the scriptable core into an Agents feature class.
        :param tensor_data: The tensor data output from the scriptable core.
        :param list_tensor_data: The List[tensor] data output from the scriptable core.
        :param list_tensor_data: The List[List[tensor]] data output from the scriptable core.
        :return: The packed Agents object.
        """
        ego_features = [list_tensor_data["agents.ego"][0].detach().numpy()]
        agent_features = [list_tensor_data["agents.agents"][0].detach().numpy()]

        return Agents(ego=ego_features, agents=agent_features)

    @torch.jit.export
    def scriptable_forward(
        self,
        tensor_data: Dict[str, torch.Tensor],
        list_tensor_data: Dict[str, List[torch.Tensor]],
        list_list_tensor_data: Dict[str, List[List[torch.Tensor]]],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, List[torch.Tensor]], Dict[str, List[List[torch.Tensor]]]]:
        """
        Inherited. See interface.
        """
        ego_history: torch.Tensor = tensor_data["past_ego_states"]
        time_stamps: torch.Tensor = tensor_data["past_time_stamps"]
        agents: List[torch.Tensor] = list_tensor_data["past_tracked_objects"]

        anchor_ego_state = ego_history[-1, :].squeeze()
        agents_tensor = _build_agents_tensor_from_raw(agents, anchor_ego_state, time_stamps, self._agents_states_dim)
        ego_tensor = build_ego_features_from_tensor(ego_history, reverse=True)
        return {}, {"agents.ego": [ego_tensor], "agents.agents": [agents_tensor]}, {}

    @torch.jit.export
    def precomputed_feature_config(self) -> Dict[str, Dict[str, str]]:
        """
        Inherited. See interface.
        """
        return _base_precomputed_feature_config(self.num_past_poses, self.past_time_horizon)
