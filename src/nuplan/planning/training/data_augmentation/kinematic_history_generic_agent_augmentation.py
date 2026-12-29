from typing import Any, List

import numpy as np
import numpy.typing as npt

from nuplan.planning.training.data_augmentation.data_augmentation_util import ConstrainedNonlinearSmoother
from nuplan.planning.training.data_augmentation.kinematic_history_agent_augmentation import _KinematicHistoryAugmentorBase


class KinematicHistoryGenericAgentAugmentor(_KinematicHistoryAugmentorBase):
    """Data augmentation that perturbs the current ego position and generates a kinematically feasible history."""

    _required_features = ("generic_agents",)
    _feature_key = "generic_agents"

    def safety_check(self, ego: npt.NDArray[np.float32], all_agents: List[npt.NDArray[np.float32]]) -> bool:
        """Check if the augmented trajectory violates backward-motion or collision checks."""
        if np.diff(ego, axis=0)[-1][0] < 0.0001:
            return False
        for agents in all_agents:
            if np.min(np.linalg.norm(np.array(agents)[:, :, :2] - ego[-1, :2], axis=1)) < 2.5:
                return False
        return True

    @staticmethod
    def _extract_ego_velocity(ego_trajectory: npt.NDArray[np.float32]) -> Any:
        return np.linalg.norm(ego_trajectory[:, 3:5], axis=1)

    @staticmethod
    def _build_perturbed_trajectory(sol: Any, optimizer: ConstrainedNonlinearSmoother) -> npt.NDArray[np.float32]:
        yaw = sol.value(optimizer.yaw)
        accel = np.concatenate((sol.value(optimizer.accel), np.zeros(1)))
        speed = sol.value(optimizer.speed)
        return np.vstack(
            [
                sol.value(optimizer.position_x),
                sol.value(optimizer.position_y),
                yaw,
                speed * np.cos(yaw),
                speed * np.sin(yaw),
                accel * np.cos(yaw),
                accel * np.sin(yaw),
            ]
        ).T

    def _is_safe(self, ego_perturb: npt.NDArray[np.float32], feat_obj: Any, batch_idx: int) -> bool:
        agents: List[npt.NDArray[np.float32]] = [
            agent_features[batch_idx] for agent_features in feat_obj.agents.values()
        ]
        return self.safety_check(ego_perturb, agents)
