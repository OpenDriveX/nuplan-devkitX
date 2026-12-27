import logging
from typing import Any, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.training.data_augmentation.abstract_data_augmentation import AbstractAugmentor
from nuplan.planning.training.data_augmentation.data_augmentation_util import (
    ConstrainedNonlinearSmoother,
    GaussianNoise,
    UniformNoise,
)
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType

logger = logging.getLogger(__name__)


class _KinematicHistoryAugmentorBase(AbstractAugmentor):
    """Shared kinematic history perturbation solver for Agents and GenericAgents."""

    _feature_key: str = "agents"

    def __init__(
        self,
        dt: float,
        mean: List[float],
        std: List[float],
        low: List[float],
        high: List[float],
        augment_prob: float,
        use_uniform_noise: bool = False,
    ) -> None:
        self._dt = dt
        self._random_offset_generator = UniformNoise(low, high) if use_uniform_noise else GaussianNoise(mean, std)
        self._augment_prob = augment_prob

    @staticmethod
    def _extract_ego_velocity(ego_trajectory: npt.NDArray[np.float32]) -> Any:
        return np.linalg.norm(np.diff(ego_trajectory[:, :2], axis=0), axis=1)

    @staticmethod
    def _build_perturbed_trajectory(sol: Any, optimizer: ConstrainedNonlinearSmoother) -> npt.NDArray[np.float32]:
        return np.vstack(
            [sol.value(optimizer.position_x), sol.value(optimizer.position_y), sol.value(optimizer.yaw)]
        ).T

    def _is_safe(self, ego_perturb: npt.NDArray[np.float32], feat_obj: Any, batch_idx: int) -> bool:
        return self.safety_check(ego_perturb, feat_obj.agents[batch_idx])  # type: ignore[attr-defined]

    def augment(
        self, features: FeaturesType, targets: TargetsType, scenario: Optional[AbstractScenario] = None
    ) -> Tuple[FeaturesType, TargetsType]:
        """Inherited, see superclass."""
        if np.random.rand() >= self._augment_prob:
            return features, targets

        feat_obj = features[self._feature_key]
        for batch_idx in range(len(feat_obj.ego)):
            trajectory_length = len(feat_obj.ego[batch_idx]) - 1
            optimizer = ConstrainedNonlinearSmoother(trajectory_length, self._dt)
            ego_trajectory: npt.NDArray[np.float32] = np.copy(feat_obj.ego[batch_idx])
            ego_trajectory[-1, :3] += self._random_offset_generator.sample()
            ego_velocity = self._extract_ego_velocity(ego_trajectory)
            x_curr = [ego_trajectory[0, 0], ego_trajectory[0, 1], ego_trajectory[0, 2], ego_velocity[0]]
            optimizer.set_reference_trajectory(x_curr, ego_trajectory[:, :3])
            try:
                sol = optimizer.solve()
            except RuntimeError:
                logger.error("Smoothing failed! Use G.T. instead")
                return features, targets
            if not sol.stats()["success"]:
                logger.warning("Smoothing failed with status %s! Use G.T. instead" % sol.stats()["return_status"])
                return features, targets
            ego_perturb = self._build_perturbed_trajectory(sol, optimizer)
            if self._is_safe(ego_perturb, feat_obj, batch_idx):
                feat_obj.ego[batch_idx] = np.float32(ego_perturb)
        return features, targets


class KinematicHistoryAgentAugmentor(_KinematicHistoryAugmentorBase):
    """Data augmentation that perturbs the current ego position and generates a kinematically feasible history."""

    _required_features = ("agents",)
    _feature_key = "agents"

    def safety_check(self, ego: npt.NDArray[np.float32], agents: npt.NDArray[np.float32]) -> bool:
        """Check if the augmented trajectory violates backward-motion or collision checks."""
        if np.diff(ego, axis=0)[-1][0] < 0.0001:
            return False
        dist_to_the_closest_agent = np.min(np.linalg.norm(np.array(agents)[:, :, :2] - ego[-1, :2], axis=1))
        return bool(dist_to_the_closest_agent >= 2.5)
