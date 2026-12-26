import time
from typing import Any, List, Optional, Type, Union, cast

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.trajectory import build_ml_trajectory_fast
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
    PlannerReport,
)
from nuplan.planning.simulation.planner.ml_planner.model_loader import ModelLoader
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    _transform_predictions_to_arrays_fast,
    transform_predictions_to_states,
)
from nuplan.planning.simulation.planner.planner_report import MLPlannerReport
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory


class MLPlanner(AbstractPlanner):
    """
    Implements abstract planner interface.
    Used for simulating any ML planner trained through the nuPlan training framework.
    """

    def __init__(self, model: TorchModuleWrapper, device: Optional[Union[str, Any]] = "auto") -> None:
        """
        Initializes the ML planner class.
        :param model: Model to use for inference.
        :param device: Optional inference device override ('auto'/None, 'cpu', 'cuda', or torch.device).
        """
        self._future_horizon = model.future_trajectory_sampling.time_horizon
        self._step_interval = model.future_trajectory_sampling.step_time
        self._num_output_dim = model.future_trajectory_sampling.num_poses

        self._model_loader = ModelLoader(model, device=device)

        self._initialization: Optional[PlannerInitialization] = None

        # Runtime stats for the MLPlannerReport
        self._feature_building_runtimes: List[float] = []
        self._inference_runtimes: List[float] = []

    def _infer_model(self, features: FeaturesType) -> npt.NDArray[np.float32]:
        """
        Makes a single inference on a Pytorch/Torchscript model.

        :param features: dictionary of feature types
        :return: predicted trajectory poses as a numpy array
        """
        # Propagate model
        predictions = self._model_loader.infer(features)

        # Extract trajectory prediction
        trajectory_predicted = cast(Trajectory, predictions['trajectory'])
        trajectory_tensor = trajectory_predicted.data
        trajectory = trajectory_tensor.cpu().detach().numpy()[0]  # retrive first (and only) batch as a numpy array

        return cast(npt.NDArray[np.float32], trajectory)

    def initialize(self, initialization: PlannerInitialization) -> None:
        """Inherited, see superclass."""
        self._model_loader.initialize()
        self._initialization = initialization

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def observation_type(self) -> Type[Observation]:
        """Inherited, see superclass."""
        return DetectionsTracks  # type: ignore

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        """
        Infer relative trajectory poses from model and convert to absolute agent states wrapped in a trajectory.
        Inherited, see superclass.
        """
        # Extract history
        history = current_input.history

        # Construct input features
        start_time = time.perf_counter()
        features = self._model_loader.build_features(current_input, self._initialization)
        self._feature_building_runtimes.append(time.perf_counter() - start_time)

        # Infer model
        start_time = time.perf_counter()
        predictions = self._infer_model(features)
        self._inference_runtimes.append(time.perf_counter() - start_time)

        # Convert relative poses to absolute states and wrap in a trajectory object.
        if is_fast_enabled() and len(predictions) >= 1:
            ego_buf = getattr(history, "_ego_state_buffer", None)
            ego_seq = ego_buf if ego_buf is not None else history.ego_states
            if len(ego_seq) >= 2:
                trajectory = build_ml_trajectory_fast(
                    InterpolatedTrajectory,
                    predictions,
                    ego_seq,
                    self._future_horizon,
                    self._step_interval,
                )
                if trajectory is None:
                    ego_states_list = list(ego_seq) if ego_buf is not None else ego_seq
                    future_times_us, abs_poses, vel_body, acc_body = _transform_predictions_to_arrays_fast(
                        predictions, ego_states_list, self._future_horizon, self._step_interval  # type: ignore[arg-type]
                    )
                    trajectory = InterpolatedTrajectory.from_ego_arrays(
                        current_ego=ego_states_list[-1],
                        future_times_us=future_times_us,
                        future_poses_xyh=abs_poses,
                        future_vel_body=vel_body,
                        future_acc_body=acc_body,
                    )
            else:
                states = transform_predictions_to_states(
                    predictions, history.ego_states, self._future_horizon, self._step_interval
                )
                trajectory = InterpolatedTrajectory(states)
        else:
            states = transform_predictions_to_states(
                predictions, history.ego_states, self._future_horizon, self._step_interval
            )
            trajectory = InterpolatedTrajectory(states)

        return trajectory

    def generate_planner_report(self, clear_stats: bool = True) -> PlannerReport:
        """Inherited, see superclass."""
        report = MLPlannerReport(
            compute_trajectory_runtimes=self._compute_trajectory_runtimes,
            feature_building_runtimes=self._feature_building_runtimes,
            inference_runtimes=self._inference_runtimes,
        )
        if clear_stats:
            self._compute_trajectory_runtimes: List[float] = []
            self._feature_building_runtimes = []
            self._inference_runtimes = []
        return report
