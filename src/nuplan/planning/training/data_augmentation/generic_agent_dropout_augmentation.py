from typing import Optional, Tuple

import numpy as np

from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.training.data_augmentation.abstract_data_augmentation import AbstractAugmentor
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType


class GenericAgentDropoutAugmentor(AbstractAugmentor):
    """Data augmentation that randomly drops out a part of agents in the scene."""

    _required_features = ("generic_agents",)

    def __init__(self, augment_prob: float, dropout_rate: float) -> None:
        self._augment_prob = augment_prob
        self._dropout_rate = dropout_rate

    def augment(
        self, features: FeaturesType, targets: TargetsType, scenario: Optional[AbstractScenario] = None
    ) -> Tuple[FeaturesType, TargetsType]:
        """Inherited, see superclass."""
        if np.random.rand() >= self._augment_prob:
            return features, targets

        for feature_name in features['generic_agents'].agents.keys():
            for batch_idx in range(len(features['generic_agents'].agents[feature_name])):
                num_agents = features['generic_agents'].agents[feature_name][batch_idx].shape[1]
                keep_mask = np.random.choice(
                    [True, False], num_agents, p=[1.0 - self._dropout_rate, self._dropout_rate]
                )
                agent_indices = np.arange(num_agents)[keep_mask]
                features['generic_agents'].agents[feature_name][batch_idx] = (
                    features['generic_agents'].agents[feature_name][batch_idx].take(agent_indices, axis=1)
                )

        return features, targets
