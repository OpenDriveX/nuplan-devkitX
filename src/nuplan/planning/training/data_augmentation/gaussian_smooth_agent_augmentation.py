from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter1d

from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.training.data_augmentation.abstract_data_augmentation import AbstractAugmentor
from nuplan.planning.training.data_augmentation.data_augmentation_util import GaussianNoise, UniformNoise
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType


class GaussianSmoothAgentAugmentor(AbstractAugmentor):
    """
    Augmentor that perturbs the ego's current position and future trajectory, then applies gaussian smoothing
    to generates a smooth trajectory over the current and future trajectory.
    """

    _required_features = ("agents",)
    _required_targets = ("trajectory",)

    def __init__(
        self,
        mean: List[float],
        std: List[float],
        low: List[float],
        high: List[float],
        sigma: float,
        augment_prob: float,
        use_uniform_noise: bool = False,
    ) -> None:
        self._sigma = sigma
        self._augment_prob = augment_prob
        self._random_offset_generator = UniformNoise(low, high) if use_uniform_noise else GaussianNoise(mean, std)

    def augment(
        self, features: FeaturesType, targets: TargetsType, scenario: Optional[AbstractScenario] = None
    ) -> Tuple[FeaturesType, TargetsType]:
        """Inherited, see superclass."""
        if np.random.rand() >= self._augment_prob:
            return features, targets

        ego_trajectory: npt.NDArray[np.float32] = np.concatenate(
            [features['agents'].ego[0][-1:, :], targets['trajectory'].data]
        )

        trajectory_length, _ = ego_trajectory.shape
        ego_trajectory += np.array(
            [self._random_offset_generator.sample() for _ in range(trajectory_length)]
        ) * np.expand_dims(np.exp(-np.arange(trajectory_length)), axis=1)

        step_t = np.linspace(0, 1, len(ego_trajectory))
        step_resample_t = np.linspace(0, 1, 100)
        smoothed = [
            np.interp(
                step_t,
                step_resample_t,
                gaussian_filter1d(np.interp(step_resample_t, step_t, col), self._sigma),
            )
            for col in ego_trajectory.T
        ]
        ego_perturb: npt.NDArray[np.float32] = np.vstack(smoothed).T

        features["agents"].ego[0][-1] = ego_perturb[0]
        targets["trajectory"].data = ego_perturb[1:]

        return features, targets
